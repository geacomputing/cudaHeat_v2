"""Joint GPU batch / Zarr chunk benchmark (serial, full time axis).

Run from repository root:
  python first_test/profile_io.py --source sst_40_years.zarr
  python first_test/profile_io.py --source sst_40_years.zarr --chunks 32 64 128 --batches 512 1024 2048

Requires the same environment as test_40_years.py. Temporary rechunked
inputs and output stores are removed after use. Allow sufficient scratch space.
"""
import argparse
import gc
import json
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import xarray as xr
import cupy as cp
import cupy_xarray
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from test_40_years import (
    DEVICE, VRAMMonitor, benchmark, cleanup, summarize, temporal_groups,
    reduce_groups, detect_persistence, detect_events, device_key,
    load_database, save_database, OUTPUT_DIR,
)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--chunks", nargs="+", type=int, default=[32, 64, 128, 256])
    p.add_argument("--batches", nargs="+", type=int)
    p.add_argument("--max-points", type=int, help="Override automatic maximum batch")
    p.add_argument("--start-point", type=int, default=0)
    p.add_argument("--repetitions", type=int, default=4)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--safety", type=float, default=.90)
    p.add_argument("--scratch", type=Path, default=Path("."))
    a = p.parse_args()
    if min(a.chunks) <= 0 or (a.batches and min(a.batches) <= 0):
        p.error("Chunk and batch sizes must be positive")
    if a.repetitions < 1 or a.warmup < 0 or not 0 < a.safety <= 1:
        p.error("Invalid repetitions, warmup or safety")
    if a.start_point < 0 or (a.max_points is not None and a.max_points < 1):
        p.error("Invalid point range")
    return a


def candidates(args, available, ntime, total):
    # Initial search ceiling, not a memory guarantee. OOM stops larger
    # batches for each chunk independently.
    ceiling = min(available, args.max_points or max(256, int(total / (ntime * 4 * 2))))
    if args.batches:
        return sorted(set(b for b in args.batches if b <= available and
                          (args.max_points is None or b <= args.max_points)))
    sizes = {32, 64, 128, 256, 384, 512, 640, 768, 1024}
    n = 1024
    while n < ceiling:
        sizes.add(n)
        n = ((int(n * 1.5) + 255) // 256) * 256
    sizes.add(ceiling)
    # Include aligned candidates for every requested chunk size.
    return sorted({(b // c) * c for b in sizes for c in args.chunks
                   if c <= b <= ceiling})


def prepare(source, path, start, count, chunk):
    # Stream one aligned spatial chunk at a time; no Dask, full time axis.
    for offset in range(0, count, chunk):
        block = source.isel(point=slice(start + offset, start + min(offset + chunk, count)))
        block = block.transpose("point", "time").astype("float32").load()
        ds = block.to_dataset(name="analysed_sst")
        # Strip inherited source encoding, especially source chunk sizes.
        for var in ds.variables.values():
            var.encoding.clear()
        if offset == 0:
            ds.to_zarr(path, mode="w", zarr_format=2,
                       encoding={"analysed_sst": {"chunks": (chunk, ds.sizes["time"])}})
        else:
            ds.to_zarr(path, mode="a", append_dim="point")


def run_batch(ds, batch, chunk, output, groups):
    timings = {}
    n_groups, indices, inverse = groups
    DEVICE.synchronize()
    start = time.perf_counter()
    sst = benchmark("Zarr read", lambda: ds.analysed_sst.isel(point=slice(0, batch)).load(), timings)
    gpu = benchmark("CPU -> GPU", lambda: sst.cupy.as_cupy(), timings)
    clim = benchmark("Climatology", lambda: reduce_groups(gpu.data, n_groups, indices), timings)
    threshold = benchmark("90th percentile", lambda: reduce_groups(gpu.data, n_groups, indices, True), timings)
    expanded = benchmark("Climatology expansion", lambda: clim[:, inverse], timings)
    anomaly = benchmark("Anomaly", lambda: gpu.data - expanded, timings)
    del expanded, clim
    anomaly_cpu = benchmark("Anomaly GPU -> CPU", lambda: cp.asnumpy(anomaly), timings)
    del anomaly
    expanded = benchmark("Threshold expansion", lambda: threshold[:, inverse], timings)
    del threshold
    mask = benchmark("Exceedance mask", lambda: gpu.data > expanded, timings)
    del expanded, gpu
    persistence = benchmark("120-hour persistence", lambda: detect_persistence(mask), timings)
    del mask
    events = benchmark("Event identification", lambda: detect_events(persistence), timings)
    del persistence
    count = benchmark("Event count", lambda: events.sum(axis=1), timings)
    del events
    count_cpu = benchmark("Count GPU -> CPU", lambda: cp.asnumpy(count), timings)
    del count

    def write():
        result = xr.Dataset(
            {"anomaly": (("point", "time"), anomaly_cpu),
             "event_count": (("point",), count_cpu)},
            coords={k: v for k, v in sst.coords.items()})
        result.to_zarr(output, mode="w", zarr_format=2,
                       encoding={"anomaly": {"chunks": (chunk, sst.sizes["time"])},
                                 "event_count": {"chunks": (chunk,)}})
    benchmark("Zarr write", write, timings)
    elapsed = time.perf_counter() - start
    compute = sum(timings[k] for k in ("Climatology", "90th percentile",
                  "Climatology expansion", "Anomaly", "Threshold expansion",
                  "Exceedance mask", "120-hour persistence", "Event identification", "Event count"))
    return dict(points=batch, elapsed=elapsed, throughput=batch / elapsed,
                compute_throughput=batch / compute, events=int(count_cpu.sum()),
                timings=timings)


def plot(report, path):
    fig, axes = plt.subplots(2, 1, figsize=(12, 9), sharex=True, layout="constrained")
    colors = plt.get_cmap("tab10")
    for i, chunk in enumerate(report["configuration"]["chunks"]):
        rows = [r for r in report["results"] if r["chunk"] == chunk and r["status"] == "success"]
        if not rows:
            continue
        x = [r["points"] for r in rows]
        color = colors(i % 10)
        axes[0].errorbar(x, [r["throughput"]["median"] for r in rows],
                         yerr=[r["throughput"]["std"] for r in rows], marker="o",
                         capsize=3, color=color, label=f"Chunk {chunk}")
        axes[1].plot(x, [r["peak_vram"]["max"] for r in rows], marker="s",
                     color=color, label=f"Chunk {chunk}")
    total = report["gpu"]["total_vram_gb"]
    limit = total * report["configuration"]["safety"]
    axes[1].axhspan(limit, total, color="#e5a32c", alpha=.13)
    axes[1].axhline(limit, color="#b7791f", linestyle="--", label="Safety limit")
    axes[1].axhline(total, color="#c53030", linestyle=":", label="Total VRAM")
    best = report["optimal_configuration"]
    if best:
        axes[0].scatter(best["points"], best["throughput"]["median"], marker="*", s=180,
                        color="#25835b", zorder=5, label="Best safe configuration")
    for ax in axes:
        ax.grid(axis="y", alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("End-to-end points/s")
    axes[1].set_ylabel("Peak VRAM (GB)")
    axes[1].set_xlabel("Spatial points per batch")
    fig.suptitle("Joint batch / Zarr chunk benchmark | " + report["gpu"]["name"])
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main():
    args = arguments()
    OUTPUT_DIR.mkdir(exist_ok=True)
    args.scratch.mkdir(parents=True, exist_ok=True)
    cp.zeros(1, dtype=cp.float32)
    DEVICE.synchronize()
    free, total = cp.cuda.runtime.memGetInfo()
    name = cp.cuda.runtime.getDeviceProperties(DEVICE.id)["name"]
    if isinstance(name, bytes):
        name = name.decode()
    gpu = dict(name=name, total_vram_gb=total / 1e9, initial_free_vram_gb=free / 1e9)
    db = load_database()
    with xr.open_zarr(args.source, chunks=None) as source:
        sst = source.analysed_sst
        available = sst.sizes["point"] - args.start_point
        batches = candidates(args, available, sst.sizes["time"], total)
        chunks = sorted(set(args.chunks))
        pairs = [(c, b) for c in chunks for b in batches if b % c == 0]
        if not pairs:
            raise ValueError("No aligned batch/chunk combinations within source domain")
        n_groups, indices, inverse, grouping_time = temporal_groups(sst)
        report = dict(timestamp=datetime.now().astimezone().isoformat(), gpu=gpu,
                      benchmark_type="joint_io_v1",
                      software=dict(cupy=cp.__version__, xarray=xr.__version__, numpy=np.__version__),
                      configuration=dict(source=str(args.source), start_point=args.start_point,
                          time_steps=sst.sizes["time"], chunks=chunks, batches=batches,
                          repetitions=args.repetitions, warmup=args.warmup, safety=args.safety,
                          grouping_time=grouping_time, output_variables=["anomaly", "event_count"],
                          cache_policy="OS cache not flushed", dtype="float32"),
                      results=[], optimal_configuration=None)
        db["devices"].setdefault(device_key(gpu), {"gpu": gpu, "runs": []})["runs"].append(report)
        save_database(db)
        oom_limit = None
        for chunk in chunks:
            sizes = []
            for c, b in pairs:
                if c != chunk:
                    continue
                if oom_limit is not None and b >= oom_limit:
                    report["results"].append(dict(chunk=chunk, points=b, status="skipped_oom", global_oom_limit=oom_limit))
                else:
                    sizes.append(b)
            save_database(db)
            if not sizes:
                continue
            with tempfile.TemporaryDirectory(dir=args.scratch, prefix="cudaheat_input_") as tmp:
                path = Path(tmp) / "input.zarr"
                prepare(sst, path, args.start_point, max(sizes), chunk)
                with xr.open_zarr(path, chunks=None) as ds:
                    for batch in sizes:
                        runs = []
                        monitor = None
                        try:
                            for i in range(args.warmup + args.repetitions):
                                cleanup()
                                with tempfile.TemporaryDirectory(dir=args.scratch, prefix="cudaheat_output_") as out:
                                    with VRAMMonitor() as monitor:
                                        result = run_batch(ds, batch, chunk, Path(out) / "output.zarr",
                                                           (n_groups, indices, inverse))
                                if i >= args.warmup:
                                    result["peak_vram_gb"] = monitor.peak_gb
                                    runs.append(result)
                            row = dict(chunk=chunk, points=batch, status="success", repetitions=runs)
                            for key in ("elapsed", "throughput", "compute_throughput"):
                                row[key] = summarize([r[key] for r in runs])
                            row["peak_vram"] = summarize([r["peak_vram_gb"] for r in runs])
                            row["operation_timings"] = {k: summarize([r["timings"][k] for r in runs])
                                                        for k in runs[0]["timings"]}
                            report["results"].append(row)
                            print(f"Chunk {chunk}, batch {batch}: {row['throughput']['median']:.2f} points/s")
                        except cp.cuda.memory.OutOfMemoryError as exc:
                            report["results"].append(dict(chunk=chunk, points=batch, status="oom",
                                error=str(exc), completed_repetitions=runs,
                                observed_peak_vram_gb=monitor.peak_gb if monitor else None))
                            oom_limit = batch if oom_limit is None else min(oom_limit, batch)
                            report["global_oom_limit"] = oom_limit
                            for b in sizes:
                                if b > batch:
                                    report["results"].append(dict(chunk=chunk, points=b, status="skipped_oom", global_oom_limit=oom_limit))
                            print(f"OOM: chunk {chunk}, batch {batch}; skipping all batches >= {oom_limit} across remaining chunks")
                            break
                        finally:
                            cleanup()
                            safe = [r for r in report["results"] if r["status"] == "success"
                                    and r["peak_vram"]["max"] <= total / 1e9 * args.safety]
                            report["optimal_configuration"] = max(safe, key=lambda r: r["throughput"]["median"]) if safe else None
                            save_database(db)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    plot(report, OUTPUT_DIR / f"joint_io_{stamp}.png")
    print("Best:", {k: report["optimal_configuration"][k] for k in ("chunk", "points", "throughput", "peak_vram")} if report["optimal_configuration"] else None)


if __name__ == "__main__":
    main()
