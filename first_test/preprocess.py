import time
import xarray as xr
import numpy as np
from pathlib import Path

FILE = "/home/user/Documents/Gea/cudaheat/benchmarks/extend_NETCDF_create40_years_timespan/sst_40_years.nc"

ZARR = Path("sst_40_years.zarr")

CHUNK_POINTS = 32
LAT_BLOCK = 4
MAX_GAP_HOURS = 3

if ZARR.exists():
    raise FileExistsError(ZARR)

ds = xr.open_dataset(FILE)

start = time.perf_counter()

nlat = ds.sizes["latitude"]
nlon = ds.sizes["longitude"]
ntime = ds.sizes["time"]
if not np.all(np.diff(ds.time.values) == np.timedelta64(1, "h")):
    raise ValueError("Expected a continuous hourly time axis")

written = 0
removed = 0

for i in range(0, nlat, LAT_BLOCK):

    block = ds["analysed_sst"].isel(
        latitude=slice(i, i + LAT_BLOCK)
    )

    block = (
        block
        .stack(point=("latitude", "longitude"))
        .transpose("point", "time")
        .reset_index("point")
        .astype("float32")
        .load()
    )

    block = block.assign_coords(
        point=np.arange(i * nlon, i * nlon + block.sizes["point"])
    )

    # Permanently missing points are treated as land.
    missing = block.isnull()
    land = missing.all("time").values
    removed += int(land.sum())
    block = block.isel(point=np.flatnonzero(~land))
    if not block.sizes["point"]:
        continue
    # Fill only bounded short gaps on the original hourly time axis.
    values = block.values
    for row in np.flatnonzero(np.isnan(values).any(axis=1)):
        series = values[row]
        bad = np.isnan(series)
        edges = np.flatnonzero(np.diff(np.r_[False, bad, False]))
        for left, right in edges.reshape(-1, 2):
            if left == 0 or right == len(series) or right - left > MAX_GAP_HOURS:
                raise ValueError(f"Unfillable gap at point {block.point.values[row]}, time index {left}, length {right-left}")
            series[left:right] = np.linspace(series[left-1], series[right], right-left+2)[1:-1]
    if np.isnan(values).any():
        raise ValueError("NaN remains after interpolation")
    output = block.to_dataset(name="analysed_sst")

    if written == 0:

        output.to_zarr(
            ZARR,
            mode="w",
            zarr_format=2,
            encoding={
                "analysed_sst": {
                    "chunks": (CHUNK_POINTS, ntime)
                }
            }
        )

    else:

        output.to_zarr(
            ZARR,
            mode="a",
            append_dim="point"
        )

    written += block.sizes["point"]
    print(f"Latitude rows: {min(i + LAT_BLOCK, nlat)}/{nlat}")

ds.close()
if not written:
    raise ValueError("No valid ocean points found")
print(f"Ocean points: {written}; removed permanently missing points: {removed}")

print(f"Conversion time: {time.perf_counter() - start:.2f} s")