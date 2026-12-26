"""Generate a synthetic hourly SST benchmark directly on the target machine.

Requires copernicusmarine, xarray, numpy, pandas, netCDF4.
Authenticate with Copernicus Marine before running. No command-line arguments.
Synthetic extension is for computational benchmarking, not climate projections.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import copernicusmarine
from netCDF4 import Dataset

DATASET_ID = "cmems_obs-sst_med_phy-sst_nrt_diurnal-oi-0.0625deg_PT1H-m"
VARIABLE = "analysed_sst"
LON_MIN, LON_MAX = 20, 36
LAT_MIN, LAT_MAX = 31, 41
START = "2019-01-01T00:00:00"
END = "2026-12-01T23:00:00"
YEARS = 40
WARMING_PER_YEAR = 0.02
BLOCK_HOURS = 168
OUTPUT = Path("sst_40_years.nc")
CACHE = Path("sst_cmems_source.nc")


def download():
    if CACHE.exists():
        raise FileExistsError(f"Existing source cache: {CACHE}; rename or remove it before downloading")
    tmp = CACHE.with_suffix(".partial.nc")
    if tmp.exists():
        raise FileExistsError(tmp)
    with copernicusmarine.open_dataset(
        dataset_id=DATASET_ID, variables=[VARIABLE],
        minimum_longitude=LON_MIN, maximum_longitude=LON_MAX,
        minimum_latitude=LAT_MIN, maximum_latitude=LAT_MAX,
        start_datetime=START, end_datetime=END,
    ) as ds:
        sst = ds[VARIABLE].transpose("time", "latitude", "longitude")
        times = pd.DatetimeIndex(sst.time.values)
        validate(times)
        with Dataset(tmp, "w") as out:
            create(out, sst.latitude.values, sst.longitude.values, sst.attrs)
            for i in range(0, len(times), BLOCK_HOURS):
                j = min(i + BLOCK_HOURS, len(times))
                out.variables[VARIABLE][i:j] = sst.isel(time=slice(i,j)).values.astype("float32")
                out.variables["time"][i:j] = hours(times[i:j])
                print(f"Downloaded {j:,}/{len(times):,} hours", flush=True)
    tmp.rename(CACHE)


def validate(times):
    if len(times) < 24 * 365:
        raise ValueError("At least one year of hourly data is required")
    if not np.all(np.diff(times.asi8) == 3600 * 10**9):
        raise ValueError("Source time axis must be continuous and hourly")


def hours(times):
    return (times.asi8 // (3600 * 10**9)).astype("int64")


def create(out, lat, lon, attrs):
    out.createDimension("time", None)
    out.createDimension("latitude", len(lat))
    out.createDimension("longitude", len(lon))
    for name, vals, units in (("latitude", lat, "degrees_north"), ("longitude", lon, "degrees_east")):
        v = out.createVariable(name, "f8", (name,))
        v[:] = vals
        v.units = units
    t = out.createVariable("time", "i8", ("time",))
    t.units = "hours since 1970-01-01 00:00:00"
    t.calendar = "proleptic_gregorian"
    v = out.createVariable(VARIABLE, "f4", ("time", "latitude", "longitude"),
                           fill_value=np.float32(np.nan),
                           chunksizes=(min(24, BLOCK_HOURS), len(lat), len(lon)))
    for k in ("units", "standard_name", "long_name"):
        if k in attrs:
            v.setncattr(k, attrs[k])


def extend():
    tmp = OUTPUT.with_suffix(".partial.nc")
    if OUTPUT.exists() or tmp.exists():
        raise FileExistsError(f"Output or partial file already exists: {OUTPUT}")
    with Dataset(CACHE) as src:
        times = pd.to_datetime(np.asarray(src.variables["time"][:]), unit="h")
        validate(times)
        end = times[0] + pd.DateOffset(years=YEARS)
        target = pd.date_range(times[0], end, freq="h", inclusive="left")
        if len(target) < len(times):
            raise ValueError("Target duration is shorter than source")
        # Prefer complete calendar years for repeatable seasonal cycles.
        complete = [y for y in sorted(set(times.year))
                    if pd.Timestamp(y,1,1) >= times[0]
                    and pd.Timestamp(y+1,1,1)-pd.Timedelta(hours=1) <= times[-1]]
        if not complete:
            raise ValueError("Source must contain at least one complete calendar year")
        lookup = {t: i for i,t in enumerate(times)}
        v = src.variables[VARIABLE]
        attrs = {k:v.getncattr(k) for k in v.ncattrs()}
        with Dataset(tmp, "w") as out:
            create(out, src.variables["latitude"][:], src.variables["longitude"][:], attrs)
            out.setncattr("synthetic_benchmark", "Original CMEMS record followed by calendar-aligned cyclic SST with linear warming; not a scientific projection")
            out.setncattr("original_timesteps", len(times))
            out.setncattr("warming_per_year", WARMING_PER_YEAR)
            out.setncattr("source_dataset", DATASET_ID)
            for i in range(0, len(target), BLOCK_HOURS):
                j = min(i+BLOCK_HOURS, len(target))
                block = target[i:j]
                ids = []
                for k,t in enumerate(block, start=i):
                    if k < len(times):
                        ids.append(k)
                        continue
                    year = complete[(t.year - times[-1].year - 1) % len(complete)]
                    try:
                        source_t = t.replace(year=year)
                    except ValueError:  # February 29 in a non-leap source year
                        source_t = t.replace(year=year, day=28)
                    ids.append(lookup[source_t])
                # Read contiguous source runs rather than one remote slice per hour.
                cuts = np.r_[0, np.flatnonzero(np.diff(ids) != 1)+1, len(ids)]
                values = np.empty((len(ids), len(src.dimensions["latitude"]), len(src.dimensions["longitude"])), dtype=np.float32)
                for a,b in zip(cuts[:-1],cuts[1:]):
                    values[a:b] = np.ma.asarray(v[ids[a]:ids[b-1]+1], dtype=np.float32).filled(np.nan)
                trend = np.maximum(0, np.arange(i,j)-len(times)+1) * (WARMING_PER_YEAR/(365.2425*24))
                values += trend.astype(np.float32)[:,None,None]
                out.variables[VARIABLE][i:j] = values
                out.variables["time"][i:j] = hours(block)
                if i % (BLOCK_HOURS*20) == 0 or j == len(target):
                    print(f"Generated {j:,}/{len(target):,} hours", flush=True)
    tmp.rename(OUTPUT)


if __name__ == "__main__":
    if not CACHE.exists():
        download()
    else:
        print(f"Reusing local source cache: {CACHE}")
    extend()
    print(f"Created {OUTPUT.resolve()}")
