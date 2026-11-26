#!/usr/bin/env python3
"""Download and subset NOAA CoralTemp v3.1 daily SST for Phuket--Similan.

The program downloads one global daily NetCDF file at a time per worker,
extracts only the approved study rectangle, and writes one compact file per
calendar year. Existing valid yearly outputs are skipped, so interrupted runs
can be resumed safely.
"""

from __future__ import annotations

import argparse
import calendar
import concurrent.futures as futures
import datetime as dt
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import xarray as xr


BASE_URL = (
    "https://www.star.nesdis.noaa.gov/pub/socd/mecb/crw/data/5km/"
    "v3.1_op/nc/v1.0/daily/sst"
)
LAT_MIN, LAT_MAX = 8.00, 8.75
LON_MIN, LON_MAX = 97.45, 98.40
NETCDF_LOCK = threading.Lock()


def dates_between(start: dt.date, end: dt.date):
    day = start
    while day <= end:
        yield day
        day += dt.timedelta(days=1)


def expected_dates(year: int, start: dt.date, end: dt.date) -> list[dt.date]:
    lo = max(start, dt.date(year, 1, 1))
    hi = min(end, dt.date(year, 12, 31))
    return list(dates_between(lo, hi)) if lo <= hi else []


def url_for(day: dt.date) -> str:
    stamp = day.strftime("%Y%m%d")
    return f"{BASE_URL}/{day.year}/coraltemp_v3.1_{stamp}.nc"


def fetch(day: dt.date, temp_dir: Path, retries: int) -> tuple[dt.date, np.ndarray, np.ndarray, np.ndarray]:
    stamp = day.strftime("%Y%m%d")
    target = temp_dir / f"coraltemp_v3.1_{stamp}.nc"
    url = url_for(day)
    last_error: Exception | None = None

    for attempt in range(1, retries + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "phuket-similan-research/1.0"})
            with urllib.request.urlopen(request, timeout=180) as response, target.open("wb") as handle:
                shutil.copyfileobj(response, handle, length=1024 * 1024)

            # HDF5/NetCDF builds are not universally thread-safe. Downloads may
            # run concurrently, but file reads are serialized for portability.
            with NETCDF_LOCK:
                with xr.open_dataset(target) as source:
                    regional = source["analysed_sst"].sel(
                        lat=slice(LAT_MIN, LAT_MAX), lon=slice(LON_MIN, LON_MAX)
                    ).isel(time=0).load()
                    values = regional.values.astype("float32")
                    lat = regional["lat"].values.astype("float32")
                    lon = regional["lon"].values.astype("float32")

            if values.shape != (15, 19):
                raise ValueError(f"unexpected regional grid {values.shape} on {day}")
            if not np.isfinite(values).any():
                raise ValueError(f"no valid regional SST values on {day}")
            return day, values, lat, lon
        except (OSError, ValueError, urllib.error.URLError) as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(min(2**attempt, 30))
        finally:
            target.unlink(missing_ok=True)

    raise RuntimeError(f"failed {day} after {retries} attempts: {last_error}")


def valid_existing(path: Path, dates: list[dt.date]) -> bool:
    if not path.exists():
        return False
    try:
        with xr.open_dataset(path) as ds:
            return (
                ds.sizes.get("time") == len(dates)
                and ds.sizes.get("lat") == 15
                and ds.sizes.get("lon") == 19
                and ds.time.values[0].astype("datetime64[D]") == np.datetime64(dates[0])
                and ds.time.values[-1].astype("datetime64[D]") == np.datetime64(dates[-1])
            )
    except (OSError, ValueError, IndexError):
        return False


def write_year(path: Path, dates: list[dt.date], results, source_urls: list[str]) -> None:
    ordered = sorted(results, key=lambda item: item[0])
    received = [item[0] for item in ordered]
    if received != dates:
        missing = sorted(set(dates) - set(received))
        raise RuntimeError(f"year incomplete; missing {missing[:10]}")

    data = np.stack([item[1] for item in ordered])
    lat, lon = ordered[0][2], ordered[0][3]
    ds = xr.Dataset(
        data_vars={"analysed_sst": (("time", "lat", "lon"), data)},
        coords={
            "time": np.asarray(dates, dtype="datetime64[D]"),
            "lat": lat,
            "lon": lon,
        },
        attrs={
            "title": "Regional subset of NOAA Coral Reef Watch CoralTemp v3.1 daily SST",
            "source": "NOAA Coral Reef Watch CoralTemp v3.1",
            "source_base_url": BASE_URL,
            "study_area": "Phuket--Similan rectangular domain",
            "geospatial_lat_min": LAT_MIN,
            "geospatial_lat_max": LAT_MAX,
            "geospatial_lon_min": LON_MIN,
            "geospatial_lon_max": LON_MAX,
            "history": f"Created {dt.datetime.now(dt.timezone.utc).isoformat()}",
        },
    )
    ds["analysed_sst"].attrs.update(
        long_name="analysed sea surface temperature",
        standard_name="sea_surface_temperature",
        units="degrees_Celsius",
    )
    encoding = {"analysed_sst": {"zlib": True, "complevel": 5, "dtype": "float32"}}
    temporary = path.with_suffix(".nc.part")
    ds.to_netcdf(temporary, engine="netcdf4", encoding=encoding)
    ds.close()
    os.replace(temporary, path)

    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix(".nc.sha256").write_text(f"{checksum}  {path.name}\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=dt.date.fromisoformat, default=dt.date(1985, 1, 1))
    parser.add_argument("--end", type=dt.date.fromisoformat, default=dt.date(2025, 12, 31))
    parser.add_argument("--output", type=Path, default=Path("data/coraltemp_regional"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--retries", type=int, default=5)
    args = parser.parse_args()
    if args.start > args.end:
        parser.error("--start must not be after --end")

    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="coraltemp_") as tmp:
        temp_dir = Path(tmp)
        for year in range(args.start.year, args.end.year + 1):
            dates = expected_dates(year, args.start, args.end)
            output = args.output / f"coraltemp_phuket_similan_{year}.nc"
            if valid_existing(output, dates):
                print(f"SKIP {year}: valid output already exists", flush=True)
                continue

            print(f"START {year}: {len(dates)} daily files", flush=True)
            results = []
            with futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
                jobs = {pool.submit(fetch, day, temp_dir, args.retries): day for day in dates}
                try:
                    for number, job in enumerate(futures.as_completed(jobs), start=1):
                        results.append(job.result())
                        if number % 25 == 0 or number == len(dates):
                            print(f"  {year}: {number}/{len(dates)}", flush=True)
                except Exception:
                    for job in jobs:
                        job.cancel()
                    raise

            write_year(output, dates, results, [url_for(day) for day in dates])
            print(f"DONE {year}: {output}", flush=True)


if __name__ == "__main__":
    main()
