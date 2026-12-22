"""Score a calendar-year run against observations: score_obs.py <run_dir> <year> [section ...].

Sections (default: all that have data): rad, precip, o3, iso, aeronet, rnpb.
  rad      CERES EBAF-TOA Ed4.2.1 monthly: absorbed solar, OLR, net TOA, total cloud area
  precip   GPCP v2.3 monthly precipitation
  o3       CAMS EAC4 monthly total column ozone and ozone on pressure levels
  iso      GNIP station climatology (precipitation-weighted delta18O, deltaD, d-excess; a climatology, not the run year)
  aeronet  AERONET V3 level 2.0 daily AOD at 550 nm (monthly means of daily values at each site)
  rnpb     station table of 222Rn / 210Pb surface air and 210Pb deposition (obs_tracers/rnpb_stations.csv)

Gridded observations are sampled at the nearest grid point to each cell centre and compared with cell-area weights;
station data are compared with the nearest cell. The run's monthly.zarr must hold 12 calendar months of `year`.
Prints a summary and writes <run_dir>/analysis/score_<section>.json for comparing experiments.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

warnings.filterwarnings("ignore")

OBS = Path("/mnt/ssd/aoba_outputs/obs_tracers")
ISO_CLIM = Path("/mnt/ssd/aoba_outputs/obs_isotopes/gnip1994_station_climatology.csv")
BANDS = [(-90, -60), (-60, -30), (-30, -10), (-10, 10), (10, 30), (30, 60), (60, 90)]
O3_LEVELS = [850, 500, 250, 100, 50, 10]
DAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=np.float64)


class Run:
    def __init__(self, run: Path, year: int):
        self.dir, self.year = run, year
        self.ds = xr.open_zarr(next(run.glob("year_*/monthly.zarr")), consolidated=False)
        if self.ds.sizes["time"] != 12:
            raise SystemExit(f"need 12 calendar months, got {self.ds.sizes['time']}")
        mesh = xr.open_zarr(run / "mesh.zarr", consolidated=False)
        self.lat = mesh.lat_cell.values.astype(np.float64)
        self.lon = np.mod(mesh.lon_cell.values.astype(np.float64), 360.0)
        self.area = mesh.area_cell.values.astype(np.float64)
        self.w = self.area / self.area.sum()
        xyz = _xyz(self.lat, self.lon)
        from scipy.spatial import cKDTree
        self.tree = cKDTree(xyz)

    def v(self, name: str) -> np.ndarray:
        return self.ds[name].values.astype(np.float64)

    def nearest_cell(self, lat, lon) -> np.ndarray:
        return self.tree.query(_xyz(np.asarray(lat, float), np.mod(np.asarray(lon, float), 360.0)))[1]


def _xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)


def _grid_index(run: Run, glat: np.ndarray, glon: np.ndarray):
    """Nearest regular-grid indices (lat, lon) for every cell centre."""
    i_lat = np.abs(glat[None, :] - run.lat[:, None]).argmin(1)
    glon360 = np.mod(glon, 360.0)
    d = np.abs(((glon360[None, :] - run.lon[:, None]) + 180.0) % 360.0 - 180.0)
    return i_lat, d.argmin(1)


def _months_of_year(ds: xr.Dataset, year: int, tname: str = "time") -> np.ndarray:
    """Indices of the 12 months of `year` along a CF time axis opened with decode_times=False."""
    t = ds[tname]
    units = t.attrs["units"].split("since")
    step = {"days": "D", "hours": "h"}[units[0].strip()]
    y, mth, d = (int(x) for x in units[1].strip().split()[0].split("-"))
    ref = np.datetime64(f"{y:04d}-{mth:02d}-{d:02d}")
    dates = ref + (t.values.astype(np.float64) * (24 if step == "h" else 1)).astype("int64").astype("timedelta64[h]") * (
        24 if step == "D" else 1)
    yrs = dates.astype("datetime64[Y]").astype(int) + 1970
    idx = np.where(yrs == year)[0]
    if idx.size != 12:
        raise SystemExit(f"{tname}: found {idx.size} months of {year}")
    return idx


def _field_stats(run: Run, m: np.ndarray, o: np.ndarray) -> dict:
    """Area-weighted stats of annual means m, o [N] (NaN in o masked)."""
    ok = np.isfinite(o) & np.isfinite(m)
    w = run.w * ok
    w = w / w.sum()
    gm, go = (w * np.where(ok, m, 0)).sum(), (w * np.where(ok, o, 0)).sum()
    dm, do = np.where(ok, m - gm, 0), np.where(ok, o - go, 0)
    r = (w * dm * do).sum() / np.sqrt((w * dm * dm).sum() * (w * do * do).sum())
    rmse = np.sqrt((w * np.where(ok, m - o, 0) ** 2).sum())
    out = {"model": gm, "obs": go, "bias": gm - go, "r_map": r, "rmse": rmse}
    for la0, la1 in BANDS:
        b = ok & (run.lat >= la0) & (run.lat < la1)
        out[f"bias_{la0}_{la1}"] = np.average(m[b] - o[b], weights=run.area[b])
    return out


def _print_field(title: str, unit: str, s: dict) -> None:
    bands = " ".join(f"{s[f'bias_{a}_{b}']:+6.1f}" for a, b in BANDS)
    print(f"  {title:18s} model {s['model']:7.2f}  obs {s['obs']:7.2f}  bias {s['bias']:+6.2f}  r {s['r_map']:.2f}  "
          f"rmse {s['rmse']:6.2f} {unit}   band bias {bands}")


# ----------------------------------------------------------------------------------------------------------------- rad
def score_rad(run: Run) -> dict:
    p = next((OBS / "ceres_ebaf").glob("CERES_EBAF-TOA_*.nc"))
    c = xr.open_dataset(p, decode_times=False)
    it = _months_of_year(c, run.year)
    il, jl = _grid_index(run, c.lat.values, c.lon.values)
    pick = lambda k: c[k].values[it][:, il, jl].astype(np.float64)
    obs = {"asr": pick("solar_mon") - pick("toa_sw_all_mon"), "olr": pick("toa_lw_all_mon"),
           "clt": pick("cldarea_total_daynight_mon")}
    obs["net"] = obs["asr"] - obs["olr"]
    clt = run.v("clt")
    if np.nanmax(clt) <= 1.01:
        clt = clt * 100.0
    mod = {"asr": run.v("asr"), "olr": run.v("olr"), "clt": clt}
    mod["net"] = mod["asr"] - mod["olr"]
    print("rad: CERES EBAF-TOA Ed4.2.1  (band bias: " + " ".join(f"{a}..{b}" for a, b in BANDS) + ")")
    out = {}
    for k, unit in (("asr", "W/m2"), ("olr", "W/m2"), ("net", "W/m2"), ("clt", "%")):
        s = _field_stats(run, (mod[k] * DAYS[:, None]).sum(0) / 365.0, (obs[k] * DAYS[:, None]).sum(0) / 365.0)
        _print_field(k, unit, s)
        out[k] = s
    return out


# -------------------------------------------------------------------------------------------------------------- precip
def score_precip(run: Run) -> dict:
    g = xr.open_dataset(OBS / "gpcp/precip.mon.mean.nc", decode_times=False, drop_variables=["time_bnds"])
    it = _months_of_year(g, run.year)
    il, jl = _grid_index(run, g.lat.values, g.lon.values)
    o = g.precip.values[it][:, il, jl].astype(np.float64)
    m = run.v("precip_mm_day")
    print("precip: GPCP v2.3 monthly")
    s = _field_stats(run, (m * DAYS[:, None]).sum(0) / 365.0, (o * DAYS[:, None]).sum(0) / 365.0)
    _print_field("precip", "mm/d", s)
    return {"precip": s}


# ------------------------------------------------------------------------------------------------------------------ o3
def _interp_logp(field: np.ndarray, pres: np.ndarray, p_target: float) -> np.ndarray:
    """field, pres [T, K, N] with pressure decreasing with k; linear in log p; NaN outside the column."""
    lp, lt = np.log(pres), np.log(p_target)
    above = lp < lt  # levels above the target
    k = np.clip(above.argmax(1), 1, pres.shape[1] - 1)  # first level above the target
    take = lambda a, kk: np.take_along_axis(a, kk[:, None, :], 1)[:, 0, :]
    l0, l1, f0, f1 = take(lp, k - 1), take(lp, k), take(field, k - 1), take(field, k)
    out = f0 + (f1 - f0) * (lt - l0) / (l1 - l0)
    out[(lp[:, 0, :] < lt) | ~above.any(1)] = np.nan
    return out


def score_o3(run: Run) -> dict:
    out = {}
    print("o3: CAMS EAC4 monthly (reanalysis)")
    tco_p = OBS / "cams_eac4/eac4_tco3_2010.nc"
    if tco_p.exists() and run.year == 2010:
        c = xr.open_dataset(tco_p)
        il, jl = _grid_index(run, c.latitude.values, c.longitude.values)
        o = c.gtco3.values[:12][:, il, jl].astype(np.float64) / 2.1415e-5  # kg m-2 -> DU
        s = _field_stats(run, run.v("o3_tco_du").mean(0), o.mean(0))
        _print_field("total column", "DU", s)
        out["tco3"] = s
    pl_p = OBS / "cams_eac4/eac4_o3_pl_2010.nc"
    if pl_p.exists() and run.year == 2010:
        c = xr.open_dataset(pl_p)
        il, jl = _grid_index(run, c.latitude.values, c.longitude.values)
        o3m, pres = run.v("o3_vmr"), run.v("pres")
        if pres[0, 0, 0] < pres[0, -1, 0]:
            o3m, pres = o3m[:, ::-1], pres[:, ::-1]
        scale_p = 100.0 if np.nanmax(pres) > 2000 else 1.0  # Pa or hPa
        print(f"  {'level':>6s} {'model ppbv':>10s} {'CAMS ppbv':>10s} {'ratio':>6s} {'r(map)':>6s}   band ratio "
              + " ".join(f"{a}..{b}" for a, b in BANDS))
        for lev in O3_LEVELS:
            levs = c.pressure_level.values
            ik = int(np.argmin(np.abs(levs - lev)))
            o = c.go3.values[:12, ik][:, il, jl].astype(np.float64) * (28.9644 / 47.9982) * 1e9
            m = _interp_logp(o3m, pres, lev * scale_p) * 1e9
            s = _field_stats(run, np.nanmean(m, 0), o.mean(0))
            bands = []
            for la0, la1 in BANDS:
                b = (run.lat >= la0) & (run.lat < la1) & np.isfinite(np.nanmean(m, 0))
                bands.append(np.average(np.nanmean(m, 0)[b], weights=run.area[b]) / np.average(o.mean(0)[b], weights=run.area[b]))
            unit_scale = 1.0 if lev >= 100 else 1e-3
            lab = "ppbv" if lev >= 100 else "ppmv"
            print(f"  {lev:4d}hPa {s['model'] * unit_scale:10.2f} {s['obs'] * unit_scale:10.2f} {s['model'] / s['obs']:6.2f} "
                  f"{s['r_map']:6.2f}   " + " ".join(f"{x:5.2f}" for x in bands) + f"  ({lab})")
            s["band_ratio"] = bands
            out[f"o3_{lev}hPa"] = s
    if not out:
        print("  (no CAMS ozone file for this year)")
    return out


# ----------------------------------------------------------------------------------------------------------------- iso
def score_iso(run: Run) -> dict:
    g = pd.read_csv(ISO_CLIM)
    p = run.v("precip_iso_mm_day") * DAYS[:, None]
    m18, mdd = run.v("d18o_precip_pw_permil"), run.v("dd_precip_pw_permil")
    rows = []
    for st, d in g.groupby("station"):
        d = d.dropna(subset=["d18o_pw", "precip_mm_month"]).sort_values("month")
        if len(d) < 10:
            continue
        i = run.nearest_cell(d.lat.iloc[0], d.lon.iloc[0])
        mo = d.month.values.astype(int) - 1
        pw = d.precip_mm_month.values
        o18 = np.average(d.d18o_pw.values, weights=pw)
        mw = p[mo, i]
        if mw.sum() <= 0:
            continue
        r18 = np.average(m18[mo, i], weights=mw)
        rec = {"station": st, "name": d.name.iloc[0], "lat": d.lat.iloc[0], "o18": o18, "m18": r18,
               "r_season": np.corrcoef(d.d18o_pw.values, m18[mo, i])[0, 1]}
        dd = d.dropna(subset=["dd_pw"])
        if len(dd) >= 10:
            mo2, pw2 = dd.month.values.astype(int) - 1, dd.precip_mm_month.values
            rec["odd"] = np.average(dd.dd_pw.values, weights=pw2)
            rec["mdd"] = np.average(mdd[mo2, i], weights=p[mo2, i])
            rec["o18b"] = np.average(dd.d18o_pw.values, weights=pw2)
            rec["m18b"] = np.average(m18[mo2, i], weights=p[mo2, i])
        rows.append(rec)
    t = pd.DataFrame(rows)
    n_all = len(t)
    t = t[np.isfinite(t.m18)]
    out = {"n_station": len(t), "d18o_bias": (t.m18 - t.o18).mean(), "d18o_r": np.corrcoef(t.m18, t.o18)[0, 1],
           "d18o_rmse": np.sqrt(((t.m18 - t.o18) ** 2).mean()), "season_r_median": np.nanmedian(t.r_season)}
    out["n_model_nan"] = n_all - len(t)
    b = t.dropna(subset=["odd", "mdd", "m18b"])
    dex_o, dex_m = b.odd - 8 * b.o18b, b.mdd - 8 * b.m18b
    out.update({"n_dd": len(b), "dd_bias": (b.mdd - b.odd).mean(), "dd_r": np.corrcoef(b.mdd, b.odd)[0, 1],
                "dex_bias": (dex_m - dex_o).mean(), "dex_r": np.corrcoef(dex_m, dex_o)[0, 1]})
    print("iso: GNIP station climatology (precipitation-weighted annual means; obs are not the run year)")
    print(f"  d18O  n={out['n_station']:3d} bias {out['d18o_bias']:+.2f}  r {out['d18o_r']:.2f}  rmse {out['d18o_rmse']:.2f} "
          f"permil; median seasonal r {out['season_r_median']:.2f}")
    print(f"  dD    n={out['n_dd']:3d} bias {out['dd_bias']:+.1f}  r {out['dd_r']:.2f} permil")
    print(f"  d-ex  n={out['n_dd']:3d} bias {out['dex_bias']:+.1f}  r {out['dex_r']:.2f} permil (reported, not a tuning target)")
    for la0, la1 in BANDS:
        s = t[(t.lat >= la0) & (t.lat < la1)]
        if len(s):
            out[f"d18o_bias_{la0}_{la1}"] = (s.m18 - s.o18).mean()
    print("  d18O band bias " + " ".join(f"{a}..{b}:{out.get(f'd18o_bias_{a}_{b}', np.nan):+.1f}" for a, b in BANDS))
    return out


# ------------------------------------------------------------------------------------------------------------- aeronet
def _read_aeronet(year: int) -> pd.DataFrame:
    p = OBS / f"aeronet/aeronet_aod20_daily_{year}.txt"
    with open(p, encoding="latin-1") as f:
        lines = f.readlines()
    h = next(i for i, l in enumerate(lines) if l.startswith("AERONET_Site"))
    d = pd.read_csv(p, skiprows=h, encoding="latin-1", na_values=[-999.0, "-999.000000"])
    d.columns = [c.strip() for c in d.columns]
    a500, a440, a675 = d["AOD_500nm"], d["AOD_440nm"], d["AOD_675nm"]
    ae = d.get("440-870_Angstrom_Exponent")
    # 550 nm from 500 nm with the 440-870 Angstrom exponent; fall back to the 440/675 pair
    a550 = a500 * (550 / 500) ** (-ae)
    fb = np.log(a440 / a675) / np.log(675 / 440)
    a550 = a550.fillna(a675 * (550 / 675) ** (-fb))
    date = pd.to_datetime(d["Date(dd:mm:yyyy)"], format="%d:%m:%Y")
    lat = d.get("Site_Latitude(Degrees)")
    lon = d.get("Site_Longitude(Degrees)")
    return pd.DataFrame({"site": d["AERONET_Site"], "lat": lat, "lon": lon, "month": date.dt.month, "aod550": a550}).dropna()


def score_aeronet(run: Run) -> dict:
    d = _read_aeronet(run.year)
    mon = d.groupby(["site", "month"]).agg(aod=("aod550", "mean"), n=("aod550", "size"), lat=("lat", "first"),
                                           lon=("lon", "first")).reset_index()
    mon = mon[mon.n >= 5]
    tot = sum(run.v(f"aod_{sp}") for sp in ("ss", "so4", "bc", "oc", "dust"))
    i = run.nearest_cell(mon.lat.values, mon.lon.values)
    mon["model"] = tot[mon.month.values - 1, i]
    mon["dust_frac"] = run.v("aod_dust")[mon.month.values - 1, i] / mon.model
    site = mon.groupby("site").agg(obs=("aod", "mean"), model=("model", "mean"), nmon=("aod", "size"), lat=("lat", "first"),
                                   lon=("lon", "first"), dust=("dust_frac", "mean")).reset_index()
    site = site[site.nmon >= 6]
    lr = np.log(site.model / site.obs)
    out = {"n_site": len(site), "n_month": len(mon), "gmean_ratio": float(np.exp(lr.mean())),
           "r_log": float(np.corrcoef(np.log(site.model), np.log(site.obs))[0, 1]),
           "within_f2": float((np.abs(lr) < np.log(2)).mean()),
           "monthly_r_log": float(np.corrcoef(np.log(mon.model), np.log(mon.aod))[0, 1])}
    print(f"aeronet: V3 level 2.0, {run.year}, sites with >=6 months of >=5 days")
    print(f"  n={out['n_site']} sites  model/obs geometric-mean ratio {out['gmean_ratio']:.2f}  r(log) {out['r_log']:.2f}  "
          f"within x2 {out['within_f2'] * 100:.0f}%  monthly r(log) {out['monthly_r_log']:.2f}")
    groups = {
        "dust-dominated (model dust>50%)": site.dust > 0.5,
        "Europe": (site.lat > 35) & (site.lat < 65) & ((site.lon > -15) & (site.lon < 40)),
        "N America": (site.lat > 25) & (site.lat < 60) & (site.lon > -130) & (site.lon < -60),
        "E Asia": (site.lat > 20) & (site.lat < 50) & (site.lon > 100) & (site.lon < 145),
        "S America": (site.lat < 5) & (site.lon > -85) & (site.lon < -30),
        "Africa (S of 10N)": (site.lat < 10) & (site.lat > -35) & (site.lon > -20) & (site.lon < 55),
        "remote ocean/island": site.site.str.contains(
            "Ascension|Midway|Lanai|Nauru|Tahiti|Amsterdam|Reunion|Bermuda|Azores|Cape_Verde|Guam|Coconut|Samoa|Crozet|Kerguelen|Graciosa",
            case=False),
    }
    for g, msk in groups.items():
        s = site[msk]
        if len(s):
            gm = float(np.exp(np.log(s.model / s.obs).mean()))
            print(f"  {g:32s} n={len(s):3d}  obs {s.obs.mean():.3f}  model {s.model.mean():.3f}  geo-ratio {gm:.2f}")
            out[f"ratio_{g.split(' ')[0].lower()}"] = gm
    site.to_csv(run.dir / "analysis" / "aeronet_sites.csv", index=False)
    return out


# ---------------------------------------------------------------------------------------------------------------- rnpb
def score_rnpb(run: Run) -> dict:
    p = OBS / "rnpb_stations.csv"
    if not p.exists():
        print("rnpb: no station table yet")
        return {}
    t = pd.read_csv(p, comment="#")
    rho_scm = 1.293  # kg m-3 at 0 degC, 1013.25 hPa
    fields = {"rn222_bqscm": run.v("rn222_sfc_bq_kg").mean(0) * rho_scm,
              "pb210_mbqscm": run.v("pb210_sfc_mbq_kg").mean(0) * rho_scm,
              "pb210_dep_bqm2yr": (run.v("drydep_pb210_bq_m2s") + run.v("wetdep_pb210_bq_m2s")).mean(0) * 3.15576e7}
    out = {}
    print("rnpb: station climatologies (annual means; obs are multi-year, not the run year)")
    for var, f in fields.items():
        s = t[t.variable == var]
        if var != "pb210_dep_bqm2yr":  # surface air: the lowest model level does not represent mountain sites
            s = s[~(s.alt_m > 1500)]
        if not len(s):
            continue
        m = f[run.nearest_cell(s.lat.values, s.lon.values)]
        lr = np.log(m / s.value.values)
        out[var] = {"n": len(s), "gmean_ratio": float(np.exp(lr.mean())), "within_f2": float((np.abs(lr) < np.log(2)).mean()),
                    "r_log": float(np.corrcoef(np.log(m), np.log(s.value.values))[0, 1]) if len(s) > 2 else np.nan}
        print(f"  {var:18s} n={len(s):3d}  geo-ratio {out[var]['gmean_ratio']:.2f}  within x2 {out[var]['within_f2'] * 100:.0f}%  "
              f"r(log) {out[var]['r_log']:.2f}")
        if len(s) <= 20:
            for (_, row), mv in zip(s.iterrows(), m):
                print(f"      {row.station:24s} obs {row.value:8.3f}  model {mv:8.3f}  ratio {mv / row.value:5.2f}")
            continue
        for la0, la1 in BANDS:
            b = (s.lat.values >= la0) & (s.lat.values < la1)
            if b.sum():
                gr = float(np.exp(lr[b].mean()))
                out[var][f"ratio_{la0}_{la1}"] = gr
                print(f"      lat {la0:4d}..{la1:3d}  n={b.sum():3d}  obs median {np.median(s.value.values[b]):8.3f}  "
                      f"model median {np.median(m[b]):8.3f}  geo-ratio {gr:5.2f}")
    return out


SECTIONS = {"rad": score_rad, "precip": score_precip, "o3": score_o3, "iso": score_iso, "aeronet": score_aeronet,
            "rnpb": score_rnpb}


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else round(float(x), 5)
    if isinstance(x, np.integer):
        return int(x)
    return x


def main() -> None:
    run, year = Path(sys.argv[1]), int(sys.argv[2])
    names = sys.argv[3:] or list(SECTIONS)
    r = Run(run, year)
    (run / "analysis").mkdir(exist_ok=True)
    for n in names:  # one file per section, so sections can run in parallel
        (run / "analysis" / f"score_{n}.json").write_text(json.dumps(_jsonable(SECTIONS[n](r)), indent=1))


if __name__ == "__main__":
    main()
