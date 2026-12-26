import time
import gc
import json
import threading
import statistics
from pathlib import Path
from datetime import datetime

import numpy as np
import xarray as xr
import cupy as cp
import cupy_xarray
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ZARR = 'sst_40_years.zarr'
SIZES = [5, 10, 15, 20, 22, 24, 26, 28, 30, 35, 40]
REPETITIONS = 4
WARMUP = 1
LAT_START, LON_START = 50, 150
MAX_SIDE = max(SIZES)
VRAM_SAFETY = 0.90
VRAM_SAMPLE_INTERVAL = 0.005
OUTPUT_DIR = Path('benchmark_results')
JSON_PATH = OUTPUT_DIR / 'benchmark.json'

GPU_INDEX = cp.cuda.Device().id
DEVICE = cp.cuda.Device(GPU_INDEX)


class VRAMMonitor:
    def __init__(self):
        self.peak = 0
        self.stop_event = threading.Event()
        self.error = None

    def sample(self):
        free, total = cp.cuda.runtime.memGetInfo()
        self.peak = max(self.peak, total - free)

    def monitor(self):
        try:
            with cp.cuda.Device(GPU_INDEX):
                while not self.stop_event.is_set():
                    self.sample()
                    self.stop_event.wait(VRAM_SAMPLE_INTERVAL)
        except Exception as exc:
            self.error = exc

    def __enter__(self):
        self.sample()
        self.thread = threading.Thread(target=self.monitor, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.stop_event.set()
        self.thread.join()
        if exc_type is None:
            self.sample()
            if self.error is not None:
                raise self.error

    @property
    def peak_gb(self):
        return self.peak / 1e9


def benchmark(name, operation, timings):
    DEVICE.synchronize()
    start = time.perf_counter()
    result = operation()
    DEVICE.synchronize()
    timings[name] = time.perf_counter() - start
    print(f'{name:25s}: {timings[name]:.4f} s', flush=True)
    return result


def cleanup():
    DEVICE.synchronize()
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()


def summarize(values):
    return dict(mean=statistics.mean(values), median=statistics.median(values),
                std=statistics.stdev(values) if len(values) > 1 else 0,
                min=min(values), max=max(values))


def read_zarr():
    with xr.open_zarr(ZARR, chunks=None) as ds:
        nlat = len(np.unique(ds.latitude.values))
        nlon = len(np.unique(ds.longitude.values))
        if LAT_START + MAX_SIDE > nlat or LON_START + MAX_SIDE > nlon:
            raise ValueError('Spatial subset exceeds domain')
        ids = (np.arange(LAT_START, LAT_START + MAX_SIDE)[:, None] * nlon
               + np.arange(LON_START, LON_START + MAX_SIDE)[None, :]).ravel()
        start = time.perf_counter()
        sst = ds['analysed_sst'].isel(point=ids).load()
        elapsed = time.perf_counter() - start
    print(f'Zarr reading: {elapsed:.4f} s; {sst.nbytes / 1e9:.3f} GB')
    return sst, elapsed


def temporal_groups(sst):
    start = time.perf_counter()
    day_hour = (sst.time.dt.dayofyear + sst.time.dt.hour / 24).values
    unique, inverse = np.unique(day_hour, return_inverse=True)
    counts = np.bincount(inverse)
    order = np.argsort(inverse, kind='stable')
    groups = np.split(order, np.cumsum(counts)[:-1])
    indices = []
    for count in np.unique(counts):
        ids = np.flatnonzero(counts == count)
        indices.append((cp.asarray(ids), cp.asarray(np.stack([groups[g] for g in ids]))))
    inverse_gpu = cp.asarray(inverse)
    DEVICE.synchronize()
    elapsed = time.perf_counter() - start
    print(f'Calendar groups: {len(unique)}; sample counts: {np.unique(counts)}')
    return len(unique), indices, inverse_gpu, elapsed


def reduce_groups(data, n_groups, indices, percentile=False):
    output = cp.empty((data.shape[0], n_groups), dtype=cp.float32)
    for ids, idx in indices:
        samples = data[:, idx]
        if percentile:
            output[:, ids] = cp.percentile(samples, 90, axis=2).astype(cp.float32)
        else:
            output[:, ids] = cp.nanmean(samples, axis=2)
        del samples
    return output


def detect_persistence(mask):
    cumulative = cp.cumsum(mask, axis=1, dtype=cp.int32)
    rolling = cumulative[:, 119:].copy()
    rolling[:, 1:] -= cumulative[:, :-120]
    del cumulative
    return rolling == 120


def detect_events(persistence):
    starts = persistence.copy()
    starts[:, 1:] &= ~persistence[:, :-1]
    return starts


def profile_gpu(side, sst_max, n_groups, indices, inverse_gpu):
    timings = {}
    print(f'\nBATCH: {side} x {side}')
    spatial = (np.arange(side)[:, None] * MAX_SIDE + np.arange(side)[None, :]).ravel()
    sst = benchmark('RAM subset', lambda: sst_max.isel(point=spatial), timings)
    npoints = sst.sizes['point']
    sst_gpu = benchmark('CPU -> GPU', lambda: sst.cupy.as_cupy(), timings)
    del sst
    start = time.perf_counter()
    climatology = benchmark('Climatology', lambda: reduce_groups(sst_gpu.data, n_groups, indices), timings)
    threshold = benchmark('90th percentile', lambda: reduce_groups(sst_gpu.data, n_groups, indices, True), timings)
    climatology_full = benchmark('Climatology expansion', lambda: climatology[:, inverse_gpu], timings)
    anomaly = benchmark('Anomaly', lambda: sst_gpu.data - climatology_full, timings)
    del climatology_full, anomaly, climatology
    threshold_full = benchmark('Threshold expansion', lambda: threshold[:, inverse_gpu], timings)
    del threshold
    mask = benchmark('Exceedance mask', lambda: sst_gpu.data > threshold_full, timings)
    del threshold_full, sst_gpu
    persistence = benchmark('120-hour persistence', lambda: detect_persistence(mask), timings)
    del mask
    events = benchmark('Event identification', lambda: detect_events(persistence), timings)
    del persistence
    count = benchmark('Event count', lambda: events.sum(axis=1), timings)
    del events
    DEVICE.synchronize()
    compute_time = time.perf_counter() - start
    count_cpu = benchmark('GPU -> CPU', lambda: cp.asnumpy(count), timings)
    del count
    pipeline_time = compute_time + sum(timings[k] for k in ('RAM subset', 'CPU -> GPU', 'GPU -> CPU'))
    result = dict(side=side, points=npoints, compute_time=compute_time,
                  throughput=npoints / compute_time, pipeline_time=pipeline_time,
                  pipeline_throughput=npoints / pipeline_time,
                  reserved_vram_gb=cp.get_default_memory_pool().total_bytes() / 1e9,
                  events=int(count_cpu.sum()), timings=timings)
    print(f"Compute: {compute_time:.4f} s | {result['throughput']:.2f} points/s | Pipeline: {result['pipeline_throughput']:.2f} points/s | Events: {result['events']}")
    return result


def load_database():
    if not JSON_PATH.exists():
        return {'schema_version': 2, 'devices': {}}
    with JSON_PATH.open() as f:
        db = json.load(f)
    if 'devices' in db:
        return db
    # Migrate the previous single-GPU report without losing its results.
    if 'gpu' in db and 'results' in db:
        gpu = db['gpu']
        key = device_key(gpu)
        return {'schema_version': 2, 'devices': {key: {'gpu': gpu, 'runs': [db]}}}
    raise ValueError('Unrecognized benchmark JSON format; existing file preserved')


def device_key(gpu):
    return f"{gpu['name']} | {gpu['total_vram_gb']:.3f} GB"


def save_database(db):
    tmp = JSON_PATH.with_suffix('.json.tmp')
    with tmp.open('w') as f:
        json.dump(db, f, indent=2, allow_nan=False)
    tmp.replace(JSON_PATH)


def plot_results(report, path):
    valid = [r for r in report['results'] if r['status'] == 'success']
    if not valid:
        return
    points = [r['points'] for r in valid]
    compute = [r['throughput']['median'] for r in valid]
    pipeline = [r['pipeline_throughput']['median'] for r in valid]
    peaks = [r['peak_vram']['max'] for r in valid]
    best = report['optimal_configuration']
    total = report['gpu']['total_vram_gb']
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 10), sharex=True)
    fig.patch.set_facecolor('#f4f6fa')
    blue, teal, purple = '#2457a7', '#087f8c', '#7950a3'
    red, amber, green = '#c43d4b', '#c17a13', '#25835b'
    for ax in (ax1, ax2):
        ax.set_facecolor('white')
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['left', 'bottom']].set_color('#cbd5e1')
        ax.tick_params(colors='#475569', labelsize=10)
        ax.grid(axis='y', color='#dbe3ed', linewidth=.8)
        ax.set_axisbelow(True)
    ax1.errorbar(points, compute, yerr=[r['throughput']['std'] for r in valid], color=blue, marker='o', markeredgecolor='white', markersize=7, capsize=4, linewidth=2.3, label='GPU compute')
    ax1.errorbar(points, pipeline, yerr=[r['pipeline_throughput']['std'] for r in valid], color=teal, marker='s', markeredgecolor='white', markersize=7, capsize=4, linewidth=2.3, label='Pipeline including transfers')
    for x, y in zip(points, compute):
        ax1.annotate(f'{y:.2f}', (x, y), xytext=(0, 13), textcoords='offset points', ha='center', fontsize=9, color=blue)
    for x, y in zip(points, pipeline):
        ax1.annotate(f'{y:.2f}', (x, y), xytext=(0, -17), textcoords='offset points', ha='center', fontsize=9, color=teal)
    ax1.set_ylabel('Median throughput (points/s)')
    ax1.set_title('01  |  Processing throughput', loc='left', fontweight='bold', color='#172b45', pad=15)
    limit = total * VRAM_SAFETY
    ax2.axhspan(limit, total, color=amber, alpha=.10, zorder=0)
    ax2.fill_between(points, peaks, color=purple, alpha=.10)
    ax2.plot(points, peaks, color=purple, marker='o', markeredgecolor='white', markersize=8, linewidth=2.5, label='Observed peak VRAM')
    for x, y in zip(points, peaks):
        ax2.annotate(f'{y:.2f} GB', (x, y), xytext=(0, 12), textcoords='offset points', ha='center', fontsize=9, color=purple, bbox=dict(facecolor='white', edgecolor='none', alpha=.85, pad=1))
    ax2.axhline(total, color=red, linewidth=1.8, linestyle='--', label='Total GPU VRAM')
    ax2.axhline(limit, color=amber, linewidth=1.8, linestyle='-.', label=f'{VRAM_SAFETY:.0%} safety limit')
    ax2.set_ylabel('Peak VRAM (GB)')
    ax2.set_xlabel('Spatial points per batch')
    ax2.set_title('02  |  GPU memory footprint', loc='left', fontweight='bold', color='#172b45', pad=15)
    ticks = points.copy()
    failed = [r for r in report['results'] if r['status'] == 'oom']
    if failed:
        oom = failed[0]['points']
        ticks.append(oom)
        for ax in (ax1, ax2):
            ax.axvline(oom, color=red, linestyle=':', linewidth=1.8, label=f'OOM: {oom} points')
    if best:
        for ax in (ax1, ax2):
            ax.axvline(best['points'], color=green, linestyle='--', linewidth=1.6, label=f"Best safe batch: {best['points']}")
    for ax in (ax1, ax2):
        ax.legend(loc='upper left', bbox_to_anchor=(0, -.09 if ax is ax1 else -.20), ncol=3, frameon=False, fontsize=9)
        ax.margins(y=.20)
    ax1.set_ylim(bottom=0)
    ax2.set_ylim(0, max(total, max(peaks)) * 1.17)
    ax2.set_xticks(ticks)
    ax2.tick_params(axis='x', rotation=45)
    fig.suptitle(f"GPU BENCHMARK  |  {report['gpu']['name']}", fontsize=19, fontweight='bold', color='#172b45', y=.98)
    fig.text(.5, .94, f"{report['configuration']['time_steps']:,} hours  •  {REPETITIONS} repetitions per batch", ha='center', color='#64748b', fontsize=11)
    fig.subplots_adjust(left=.10, right=.97, top=.88, bottom=.16, hspace=.45)
    fig.savefig(path, dpi=300, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_step_timings(report, path):
    valid = [r for r in report['results'] if r['status'] == 'success']
    if not valid:
        return
    operations = list(valid[0]['operation_timings'])
    x = np.arange(len(valid))
    bottom = np.zeros(len(valid))
    fig, ax = plt.subplots(figsize=(13, 7))
    colors = plt.get_cmap('tab20').colors
    for i, operation in enumerate(operations):
        values = [r['operation_timings'][operation]['median'] for r in valid]
        ax.bar(x, values, bottom=bottom, label=operation, color=colors[i % len(colors)])
        bottom += values
    ax.set_xticks(x, [f"{r['side']}×{r['side']}\n({r['points']})" for r in valid])
    ax.set_xlabel('Batch size (points)')
    ax.set_ylabel('Median time per step (seconds)')
    ax.set_title(f"Step timings by batch size | {report['gpu']['name']}")
    ax.grid(axis='y', alpha=.25)
    ax.set_axisbelow(True)
    ax.legend(title='Step', bbox_to_anchor=(1.02, 1), loc='upper left')
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    cp.zeros(1, dtype=cp.float32)
    DEVICE.synchronize()
    name = cp.cuda.runtime.getDeviceProperties(GPU_INDEX)['name']
    if isinstance(name, bytes):
        name = name.decode()
    free, total = cp.cuda.runtime.memGetInfo()
    gpu = dict(name=name, total_vram_gb=total / 1e9, initial_free_vram_gb=free / 1e9)
    print(f'GPU: {name} | VRAM: {total / 1e9:.3f} GB')
    db = load_database()
    sst_max, read_time = read_zarr()
    n_groups, indices, inverse_gpu, grouping_time = temporal_groups(sst_max)
    timestamp = datetime.now().astimezone().isoformat()
    report = dict(timestamp=timestamp, gpu=gpu,
                  software=dict(cupy=cp.__version__, xarray=xr.__version__, numpy=np.__version__, cuda_runtime=cp.cuda.runtime.runtimeGetVersion()),
                  configuration=dict(repetitions=REPETITIONS, warmup=WARMUP, sizes=SIZES,
                                     time_steps=sst_max.sizes['time'], dtype='float32', zarr_read_time=read_time,
                                     grouping_time=grouping_time, vram_safety_fraction=VRAM_SAFETY,
                                     vram_sampling_interval=VRAM_SAMPLE_INTERVAL), results=[], optimal_configuration=None)
    entry = db['devices'].setdefault(device_key(gpu), {'gpu': gpu, 'runs': []})
    entry['runs'].append(report)
    save_database(db)
    for side in sorted(set(SIZES)):
        runs = []
        monitor = None
        try:
            for i in range(WARMUP):
                print(f'\nWARMUP {i+1}/{WARMUP}')
                cleanup()
                with VRAMMonitor() as monitor:
                    profile_gpu(side, sst_max, n_groups, indices, inverse_gpu)
            for i in range(REPETITIONS):
                print(f'\nREPETITION {i+1}/{REPETITIONS}')
                cleanup()
                with VRAMMonitor() as monitor:
                    result = profile_gpu(side, sst_max, n_groups, indices, inverse_gpu)
                result['peak_vram_gb'] = monitor.peak_gb
                runs.append(result)
                print(f'Peak VRAM: {monitor.peak_gb:.3f} GB')
            summary = dict(side=side, points=side**2, status='success', repetitions=runs)
            for key in ('compute_time', 'throughput', 'pipeline_time', 'pipeline_throughput'):
                summary[key] = summarize([r[key] for r in runs])
            summary['peak_vram'] = summarize([r['peak_vram_gb'] for r in runs])
            summary['operation_timings'] = {k: summarize([r['timings'][k] for r in runs]) for k in runs[0]['timings']}
            report['results'].append(summary)
            save_database(db)
        except (cp.cuda.memory.OutOfMemoryError, MemoryError) as exc:
            print(f'OUT OF MEMORY: {side} x {side}. Stopping subsequent configurations.')
            report['results'].append(dict(side=side, points=side**2, status='oom', error=str(exc), completed_repetitions=runs, observed_peak_vram_gb=monitor.peak_gb if monitor else None))
            save_database(db)
            break
        finally:
            cleanup()
    valid = [r for r in report['results'] if r['status'] == 'success']
    safe = [r for r in valid if r['peak_vram']['max'] <= total / 1e9 * VRAM_SAFETY]
    if safe:
        best = max(safe, key=lambda r: r['pipeline_throughput']['median'])
        report['optimal_configuration'] = dict(points=best['points'], side=best['side'], median_compute_throughput=best['throughput']['median'], median_pipeline_throughput=best['pipeline_throughput']['median'], peak_vram_gb=best['peak_vram']['max'])
    save_database(db)
    print('\nBENCHMARK SUMMARY')
    print(f"{'Points':>8} | {'Compute (s)':>12} | {'Compute p/s':>12} | {'Pipeline p/s':>12} | {'Peak VRAM':>10}")
    for r in valid:
        print(f"{r['points']:8d} | {r['compute_time']['median']:12.4f} | {r['throughput']['median']:12.2f} | {r['pipeline_throughput']['median']:12.2f} | {r['peak_vram']['max']:10.3f}")
    if valid:
        print('\nDETAILED MEDIAN TIMINGS (seconds)')
        print(f"{'Operation':25s}" + ''.join(f"{r['points']:12d}" for r in valid))
        for op in valid[0]['operation_timings']:
            print(f'{op:25s}' + ''.join(f"{r['operation_timings'][op]['median']:12.4f}" for r in valid))
    slug = ''.join(c if c.isalnum() else '_' for c in device_key(gpu))
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    plot_path = OUTPUT_DIR / f'benchmark_{slug}_{stamp}.png'
    plot_results(report, plot_path)
    step_plot_path = OUTPUT_DIR / f'step_timings_{slug}_{stamp}.png'
    plot_step_timings(report, step_plot_path)
    print('\nOptimal configuration:', report['optimal_configuration'])
    print(f'JSON: {JSON_PATH.resolve()}')
    if valid:
        print(f'Plot: {plot_path.resolve()}')
        print(f'Step timings plot: {step_plot_path.resolve()}')
    cleanup()


if __name__ == '__main__':
    main()
