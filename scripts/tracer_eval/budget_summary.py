"""Global aerosol, dust and 210Pb budgets from monthly.zarr: budget_summary.py <run_dir> [first_month last_month].

Prints emission and deposition [Tg yr-1], burden [Tg], lifetime [d] = burden / deposition, the wet share of deposition
and the closure (emission - deposition - burden change). Months are 1-based indices over all years of the run.
Each species is followed by AeroCom reference medians: Phase I (Textor et al. 2006, ACP 6, 1777, Table 10; emission,
burden, lifetime, wet share) and Phase III for 2010 (Gliss et al. 2021, ACP 21, 87, Table 3; no wet share given).
210Pb: residence 9 d (range 5-9 d of earlier studies), Liu et al. 2001, JGR 106, 12109, Table 1.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import xarray as xr

warnings.filterwarnings("ignore")
SEC_YR = 365.25 * 86400.0
# (emission Tg/yr, burden Tg, lifetime d, wet %); SO4 emission = direct emission + chemical production, OC = POM / OA
AEROCOM = {
    "AeroCom I": {"ss": (6280, 6.37, 0.41, 30.3), "so4": (186, 1.98, 4.13, 88.5), "bc": (11.3, 0.21, 6.54, 79.5),
                  "oc": (96.0, 1.76, 6.16, 78.9), "dust": (1640, 20.5, 4.04, 31.7)},
    "AeroCom III": {"ss": (4980, 8.7, 0.56, None), "so4": (143, 1.80, 4.9, None), "bc": (9.7, 0.131, 5.5, None),
                    "oc": (116, 1.91, 6.0, None), "dust": (1440, 16.6, 3.7, None)},
}


def open_run(run: Path) -> tuple[xr.Dataset, np.ndarray]:
    years = sorted(p for p in run.glob("year_*/monthly.zarr"))
    ds = xr.concat([xr.open_zarr(p, consolidated=False) for p in years], dim="time")
    area = xr.open_zarr(run / "mesh.zarr", consolidated=False).area_cell.values.astype(np.float64)
    return ds, area


def main() -> None:
    run = Path(sys.argv[1])
    ds, area = open_run(run)
    sel = slice(int(sys.argv[2]) - 1, int(sys.argv[3])) if len(sys.argv) > 3 else slice(None)
    ds = ds.isel(time=sel)
    g = lambda v: (ds[v].values.astype(np.float64) * area).sum(axis=-1)  # noqa: E731  per month, [unit m2]
    print(f"{run.name}: {ds.sizes['time']} months")
    print(f"{'species':8s} {'emis':>9s} {'dry':>9s} {'wet':>9s} {'burden':>8s} {'life_d':>7s} {'wet%':>5s} {'closure%':>8s}")
    for sp in ("ss", "so4", "bc", "oc", "dust"):
        load = "dust_col_kgm2" if sp == "dust" else f"load_{sp}_kgm2"
        need = [f"emis_{sp}_kgm2s", f"drydep_{sp}_kgm2s", f"wetdep_{sp}_kgm2s", load]
        if any(v not in ds for v in need):
            print(f"{sp:8s} (budget fields missing)")
            continue
        e, d, w, b = (g(v) for v in need)
        dep = d + w
        life = b.mean() / max(dep.mean(), 1e-30) / 86400.0
        # Closure over the period: mean emission - deposition against the drift of the monthly-mean burden
        drift = (b[-1] - b[0]) / max((len(b) - 1) * 30.4 * 86400.0, 1.0) if len(b) > 1 else 0.0
        clos = 100.0 * (e.mean() - dep.mean() - drift) / max(e.mean(), 1e-30)
        print(
            f"{sp:8s} {e.mean() * SEC_YR / 1e9:9.2f} {d.mean() * SEC_YR / 1e9:9.2f} {w.mean() * SEC_YR / 1e9:9.2f} "
            f"{b.mean() / 1e9:8.3f} {life:7.2f} {100 * w.mean() / max(dep.mean(), 1e-30):5.0f} {clos:8.1f}"
        )
        for ref, tab in AEROCOM.items():
            em, bu, lt, wt = tab[sp]
            print(f"  {ref:11s}{em:8.1f} {'':9s} {'':9s} {bu:8.3f} {lt:7.2f} {'' if wt is None else f'{wt:5.0f}'}")
    if "pb210_col_bq_m2" in ds:
        d, w = g("drydep_pb210_bq_m2s"), g("wetdep_pb210_bq_m2s")
        b = g("pb210_col_bq_m2")
        lam_pb = np.log(2.0) / (22.2 * SEC_YR)
        print(
            f"210Pb: deposition {(d + w).mean() * SEC_YR / 1e15:.3f} PBq/yr (wet {100 * w.mean() / (d + w).mean():.0f}%), "
            f"burden {b.mean() / 1e15:.4f} PBq, residence {b.mean() / (d + w).mean() / 86400:.1f} d; "
            f"source = 222Rn decay {g('emis_rn222_bq_m2s').mean() / (np.log(2) / (3.8235 * 86400)) * lam_pb * SEC_YR / 1e15:.3f} PBq/yr"
        )


if __name__ == "__main__":
    main()
