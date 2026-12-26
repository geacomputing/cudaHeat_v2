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


