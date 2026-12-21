"""550 nm AOD by species against CAMS EAC4 monthly means: compare_cams_aod.py <run_dir> <cams.nc> [first_month].

CAMS is sampled at the cell centres (nearest grid point). Model month i (0-based, from `first_month`, default 1) is
compared with CAMS month i. Prints global means, the area-weighted spatial correlation of the period mean and regional
means. Dust AOD comes from `aod_dust`, or from the dust column with a bulk 600 m2 kg-1 when the run lacks it.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import xarray as xr

warnings.filterwarnings("ignore")

SPECIES = {"total": "aod550", "dust": "duaod550", "ss": "ssaod550", "so4": "suaod550", "bc": "bcaod550", "oc": "omaod550"}
REGIONS = {  # name: (lat0, lat1, lon0, lon1) in degrees east 0..360
    "Sahara/Atlantic": (10, 30, 330, 30),
    "East Asia": (25, 45, 100, 125),
    "South Asia": (10, 30, 70, 90),
    "Europe": (40, 60, 0, 30),
    "E USA": (30, 45, 270, 290),
    "Amazon": (-15, 0, 290, 315),
    "S Africa fires": (-20, 0, 10, 35),
    "Southern Ocean": (-60, -40, 0, 360),
    "N Pacific": (30, 50, 160, 220),
    "Trop Pacific": (-10, 10, 180, 260),
}


def model_aod(ds: xr.Dataset) -> dict[str, np.ndarray]:
    out = {sp: ds[f"aod_{sp}"].values for sp in ("ss", "so4", "bc", "oc")}
    out["dust"] = ds["aod_dust"].values if "aod_dust" in ds else 600.0 * ds["dust_col_kgm2"].values
    out["total"] = sum(out[k] for k in ("ss", "so4", "bc", "oc", "dust"))
    return out


def main() -> None:
    run, cams_p = Path(sys.argv[1]), sys.argv[2]
    first = int(sys.argv[3]) - 1 if len(sys.argv) > 3 else 0
    ds = xr.concat([xr.open_zarr(p, consolidated=False) for p in sorted(run.glob("year_*/monthly.zarr"))], dim="time")
    mesh = xr.open_zarr(run / "mesh.zarr", consolidated=False)
    lat, lon, area = mesh.lat_cell.values, np.mod(mesh.lon_cell.values, 360.0), mesh.area_cell.values.astype(np.float64)
    cams = xr.open_dataset(cams_p)
    n = min(ds.sizes["time"] - first, cams.sizes["valid_time"])
    ds = ds.isel(time=slice(first, first + n))
    clat, clon = cams.latitude.values, cams.longitude.values
    i_lat = np.abs(clat[None, :] - lat[:, None]).argmin(1)
    i_lon = np.rint(lon / (clon[1] - clon[0])).astype(int) % clon.size
    mod = model_aod(ds)
    w = area / area.sum()
    print(f"{run}: {n} months vs CAMS EAC4")
    print(f"{'species':7s} {'model':>7s} {'CAMS':>7s} {'ratio':>6s} {'r(map)':>7s}   monthly global ratio")
    regional: dict[str, dict[str, tuple[float, float]]] = {}
    for sp, cv in SPECIES.items():
        obs = cams[cv].values[:n][:, i_lat, i_lon].astype(np.float64)
        m = mod[sp].astype(np.float64)
        gm, go = (m * w).sum(1), (obs * w).sum(1)
        pm, po = m.mean(0), obs.mean(0)
        dm, do = pm - (pm * w).sum(), po - (po * w).sum()
        r = (w * dm * do).sum() / np.sqrt((w * dm * dm).sum() * (w * do * do).sum())
        print(f"{sp:7s} {gm.mean():7.4f} {go.mean():7.4f} {gm.mean() / go.mean():6.2f} {r:7.2f}   "
              + " ".join(f"{x:.2f}" for x in gm / go))
        for rn, (la0, la1, lo0, lo1) in REGIONS.items():
            in_lon = (lon >= lo0) & (lon < lo1) if lo0 < lo1 else (lon >= lo0) | (lon < lo1)
            msk = (lat >= la0) & (lat < la1) & in_lon
            regional.setdefault(rn, {})[sp] = (np.average(pm[msk], weights=area[msk]), np.average(po[msk], weights=area[msk]))
    print("\nPeriod-mean regional AOD, model / CAMS")
    print(f"{'region':16s} " + " ".join(f"{sp:>13s}" for sp in SPECIES))
    for rn, d in regional.items():
        print(f"{rn:16s} " + " ".join(f"{d[sp][0]:6.3f}/{d[sp][1]:6.3f}" for sp in SPECIES))


if __name__ == "__main__":
    main()
