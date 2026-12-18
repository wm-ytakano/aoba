#!/usr/bin/env python3
"""Mirror ARCO-ERA5 (1.5 deg, 6-hourly) for ERA5 nudging and write the daily SST / sea-ice NPZ for AMIP mode.

Example (January 2010):

    python scripts/fetch_era5_nudging.py --out /mnt/ssd/era5_arco_1p5 --start 2010-01-01 --end 2010-01-31 \
        --amip-npz /mnt/ssd/era5_arco_1p5/era5_sst_sic_2010-01.npz

Then set in the run TOML:

    calendar_type = "gregorian"
    start_date = "2010-01-01"
    ocean_mode = "prescribed_sst"
    amip_sst_path = "/mnt/ssd/era5_arco_1p5/era5_sst_sic_2010-01.npz"
    enable_era5_nudging = true
    nudging_data_dir = "/mnt/ssd/era5_arco_1p5"

One year of the nudging fields and SST is about 6 GB on disk. The data are public (no registration).
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aoba.era5_nudging import (  # noqa: E402
    NUDGE_VARS_3D,
    SST_VARS_2D,
    ArcoEra5Mirror,
    build_amip_npz,
    download_arco_era5,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="mirror directory")
    ap.add_argument("--start", required=True, help="first day, YYYY-MM-DD")
    ap.add_argument("--end", required=True, help="last day, YYYY-MM-DD")
    ap.add_argument("--amip-npz", default="", help="also write daily SST / sea ice to this NPZ")
    ap.add_argument("--no-nudging-vars", action="store_true", help="fetch SST and sea ice only")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    d0, d1 = dt.date.fromisoformat(a.start), dt.date.fromisoformat(a.end)
    t0 = dt.datetime(d0.year, d0.month, d0.day) - dt.timedelta(hours=6)
    t1 = dt.datetime(d1.year, d1.month, d1.day) + dt.timedelta(hours=30)
    variables = SST_VARS_2D if a.no_nudging_vars else NUDGE_VARS_3D + SST_VARS_2D
    root = download_arco_era5(a.out, t0, t1, variables=variables, workers=a.workers)
    if a.amip_npz:
        out = build_amip_npz(ArcoEra5Mirror(root), d0, d1, a.amip_npz)
        print(f"[ERA5] wrote {out}")


if __name__ == "__main__":
    main()
