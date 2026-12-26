import time
import xarray as xr
import numpy as np
from pathlib import Path

FILE = "/home/user/Documents/Gea/cudaheat/benchmarks/extend_NETCDF_create40_years_timespan/sst_40_years.nc"

ZARR = Path("sst_40_years.zarr")

CHUNK_POINTS = 32
LAT_BLOCK = 4

if ZARR.exists():
    raise FileExistsError(ZARR)

ds = xr.open_dataset(FILE)

start = time.perf_counter()

nlat = ds.sizes["latitude"]
nlon = ds.sizes["longitude"]
ntime = ds.sizes["time"]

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

    output = block.to_dataset(name="analysed_sst")

    if i == 0:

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

    print(f"Latitude rows: {min(i + LAT_BLOCK, nlat)}/{nlat}")

ds.close()

print(f"Conversion time: {time.perf_counter() - start:.2f} s")