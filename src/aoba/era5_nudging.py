"""Large-scale nudging of winds and temperature toward ERA5, for isotope "reanalysis" runs.

AOBA Formulation Sec. 10.8, Eqs. (10.28)-(10.31). Following the IsoGSM historical isotope simulation (Yoshimura et
al., 2008, J. Geophys. Res., 113, D19108), only the large scales of horizontal wind and temperature are relaxed toward
the reanalysis; humidity, clouds and the water isotopes stay prognostic, so their budgets are the host's own.

Reference data are the public ARCO-ERA5 1.5-degree, 6-hourly, 13-pressure-level store (Carver & Merose, 2023,
Google Research), mirrored locally chunk by chunk with `download_arco_era5` (`scripts/fetch_era5_nudging.py`). The
same mirror provides daily SST and sea ice for `ocean_mode = "prescribed_sst"` through `build_amip_npz`.

Each step, after all physics:

1. ERA5 `u, v, T, z` of the two bracketing 6-hourly analyses are interpolated bilinearly to the cell centers (winds as
   3D Cartesian vectors, so the poles are regular) and linearly in time.
2. They are interpolated in height to the model layers using the ERA5 geopotential of each pressure level.
3. The model-minus-reference differences are weighted by a vertical profile that is 1 up to the second-highest ERA5
   level (100 hPa) and falls to 0 at the highest one (50 hPa), and are projected onto spherical harmonics of total
   wavenumber `n <= n_c`, the scales longer than `nudging_scale_km` (Eq. (10.29)).
4. The filtered differences relax the state with time scale `nudging_tau_hours` (Eqs. (10.30)-(10.31)). Temperature is
   changed at constant density through `theta_m`, and the embedded CRM receives the same `theta_m` increment as its
   host column; winds are nudged on the host only.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import datetime as _dt
import json
import math
import os
from pathlib import Path
import time
import urllib.request

import numpy as np
import torch

from aoba import constants as C

ARCO_ERA5_1P5_URL: str = (
    "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/"
    "1959-2022-6h-240x121_equiangular_with_poles_conservative.zarr"
)
NUDGE_VARS_3D: tuple[str, ...] = ("u_component_of_wind", "v_component_of_wind", "temperature", "geopotential")
SST_VARS_2D: tuple[str, ...] = ("sea_surface_temperature", "sea_ice_cover")
_COORDS: tuple[str, ...] = ("latitude", "longitude", "level", "time")
_EPOCH = _dt.datetime(1959, 1, 1)  # ARCO-ERA5 time axis: hours since 1959-01-01 00 UTC


# ---------------------------------------------------------------------------
# Local mirror of the ARCO-ERA5 zarr store
# ---------------------------------------------------------------------------
def _get(url: str, retries: int = 5, timeout: float = 60.0) -> bytes:
    for k in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return r.read()
        except Exception:  # noqa: BLE001 - network errors of any kind are retried
            if k == retries - 1:
                raise
            time.sleep(2.0 * (k + 1))
    raise RuntimeError("unreachable")


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def hours_since_epoch(when: _dt.datetime) -> float:
    return (when - _EPOCH).total_seconds() / 3600.0


class ArcoEra5Mirror:
    """Read-only access to a local (partial) mirror of the ARCO-ERA5 1.5-degree zarr v2 store."""

    def __init__(self, root: str | Path):
        import numcodecs

        self.root = Path(root).expanduser()
        meta_path = self.root / ".zmetadata"
        if not meta_path.is_file():
            raise FileNotFoundError(f"no ARCO-ERA5 mirror at {self.root}; run scripts/fetch_era5_nudging.py first")
        self.meta = json.loads(meta_path.read_text())["metadata"]
        self._codec = numcodecs.Blosc()
        self.lat = self._coord("latitude").astype(np.float64)      # [121] ascending, -90 .. 90
        self.lon = self._coord("longitude").astype(np.float64)     # [240] 0 .. 358.5
        self.level_hpa = self._coord("level").astype(np.float64)   # [13] 50 .. 1000
        self.hours = self._coord("time").astype(np.float64)        # hours since 1959-01-01, 6-hourly
        self._cache: dict[str, tuple[int, np.ndarray]] = {}

    def _zarray(self, var: str) -> dict:
        return self.meta[f"{var}/.zarray"]

    def _decode(self, var: str, key: str, shape: tuple[int, ...]) -> np.ndarray:
        za = self._zarray(var)
        raw = (self.root / var / key).read_bytes()
        arr = np.frombuffer(self._codec.decode(raw), dtype=np.dtype(za["dtype"]))
        return arr.reshape(shape)

    def _coord(self, var: str) -> np.ndarray:
        za = self._zarray(var)
        n, ch = int(za["shape"][0]), int(za["chunks"][0])
        parts = [self._decode(var, str(i), (min(ch, n - i * ch),)) for i in range((n + ch - 1) // ch)]
        return np.concatenate(parts)

    def time_index(self, hours: float) -> tuple[int, float]:
        """Index `i` and weight `w` so that the analysis at `hours` is `(1 - w) * A[i] + w * A[i + 1]`."""
        h = self.hours
        if not (h[0] <= hours <= h[-1]):
            raise ValueError(f"time {hours} h since 1959 is outside ARCO-ERA5 ({h[0]} - {h[-1]})")
        i = int(np.clip(np.searchsorted(h, hours, side="right") - 1, 0, h.size - 2))
        return i, float((hours - h[i]) / (h[i + 1] - h[i]))

    def has(self, var: str, i: int) -> bool:
        za = self._zarray(var)
        key = ".".join([str(i // int(za["chunks"][0]))] + ["0"] * (len(za["shape"]) - 1))
        return (self.root / var / key).is_file()

    def read(self, var: str, i: int) -> np.ndarray:
        """Analysis `i` of `var`: `[level, lon, lat]` or `[lon, lat]` as stored."""
        za = self._zarray(var)
        ch = int(za["chunks"][0])
        ic = i // ch
        hit = self._cache.get(var)
        if hit is None or hit[0] != ic:
            n_t = min(ch, int(za["shape"][0]) - ic * ch)
            key = ".".join([str(ic)] + ["0"] * (len(za["shape"]) - 1))
            if not (self.root / var / key).is_file():
                when = _EPOCH + _dt.timedelta(hours=float(self.hours[i]))
                raise FileNotFoundError(
                    f"ARCO-ERA5 mirror {self.root} lacks {var} around {when:%Y-%m-%d}; "
                    "extend it with scripts/fetch_era5_nudging.py"
                )
            self._cache[var] = (ic, self._decode(var, key, (n_t, *za["chunks"][1:])))
            hit = self._cache[var]
        return hit[1][i - ic * ch]


def download_arco_era5(
    out_dir: str | Path,
    start: _dt.datetime,
    end: _dt.datetime,
    variables: tuple[str, ...] = NUDGE_VARS_3D + SST_VARS_2D,
    url: str = ARCO_ERA5_1P5_URL,
    workers: int = 8,
    log=print,
) -> Path:
    """Mirror the chunks of `variables` that cover `[start, end]` (plus one analysis on each side) into `out_dir`."""
    root = Path(out_dir).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    zmeta = _get(f"{url}/.zmetadata")
    if not (root / ".zmetadata").is_file():
        _write_atomic(root / ".zmetadata", zmeta)
    meta = json.loads(zmeta)["metadata"]
    for name in (".zattrs", ".zgroup"):
        if not (root / name).is_file():
            try:
                _write_atomic(root / name, _get(f"{url}/{name}"))
            except Exception:  # noqa: BLE001 - optional files
                pass
    jobs: list[tuple[str, Path]] = []
    for var in (*_COORDS, *variables):
        za = meta[f"{var}/.zarray"]
        for name in (".zarray", ".zattrs"):
            if f"{var}/{name}" in meta and not (root / var / name).is_file():
                _write_atomic(root / var / name, json.dumps(meta[f"{var}/{name}"]).encode())
        if var in _COORDS:
            n, ch = int(za["shape"][0]), int(za["chunks"][0])
            jobs += [(f"{var}/{i}", root / var / str(i)) for i in range((n + ch - 1) // ch)]
    for key, path in jobs:
        if not path.is_file():
            _write_atomic(path, _get(f"{url}/{key}"))
    mirror = ArcoEra5Mirror(root)
    i0, _ = mirror.time_index(max(hours_since_epoch(start), mirror.hours[0]))
    i1, _ = mirror.time_index(min(hours_since_epoch(end), mirror.hours[-1]))
    i1 = min(i1 + 1, mirror.hours.size - 1)
    chunk_jobs: list[tuple[str, Path]] = []
    for var in variables:
        za = meta[f"{var}/.zarray"]
        ch, nd = int(za["chunks"][0]), len(za["shape"])
        for ic in range(i0 // ch, i1 // ch + 1):
            key = ".".join([str(ic)] + ["0"] * (nd - 1))
            if not (root / var / key).is_file():
                chunk_jobs.append((f"{var}/{key}", root / var / key))
    log(f"[ERA5] {len(chunk_jobs)} chunk(s) to fetch into {root}")

    def _one(job: tuple[str, Path]) -> int:
        data = _get(f"{url}/{job[0]}")
        _write_atomic(job[1], data)
        return len(data)

    done, nbytes, t0 = 0, 0, time.time()
    with ThreadPoolExecutor(max_workers=max(int(workers), 1)) as ex:
        for nb in ex.map(_one, chunk_jobs):
            done += 1
            nbytes += nb
            if done % 50 == 0 or done == len(chunk_jobs):
                log(f"[ERA5] {done}/{len(chunk_jobs)} chunks, {nbytes / 1e9:.2f} GB, {time.time() - t0:.0f} s")
    return root


def build_amip_npz(mirror: ArcoEra5Mirror, start: _dt.date, end: _dt.date, out_path: str | Path) -> Path:
    """Write daily-mean ERA5 SST [K] and sea-ice fraction for `ocean_mode = "prescribed_sst"` (`amip_sst_path`).

    `time_yr` follows `ModelCalendar.decimal_year_at` of the Gregorian calendar at noon of each day.
    """
    days = [start + _dt.timedelta(days=k) for k in range((end - start).days + 1)]
    t_yr, sst, sic = [], [], []
    for d in days:
        h0 = hours_since_epoch(_dt.datetime(d.year, d.month, d.day))
        idx = [int(round((h0 + 6.0 * k - mirror.hours[0]) / 6.0)) for k in range(4)]
        idx = [i for i in idx if 0 <= i < mirror.hours.size]
        sst.append(np.nanmean(np.stack([mirror.read("sea_surface_temperature", i) for i in idx]), axis=0).T)
        sic.append(np.nanmean(np.stack([mirror.read("sea_ice_cover", i) for i in idx]), axis=0).T)
        n_days = 366 if (d.year % 4 == 0 and (d.year % 100 != 0 or d.year % 400 == 0)) else 365
        t_yr.append(d.year + (d.timetuple().tm_yday - 1 + 0.5) / n_days)
    out = Path(out_path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out, time_yr=np.asarray(t_yr), lat_deg=mirror.lat, lon_deg=mirror.lon,
        sst_k=np.stack(sst).astype(np.float32), sic=np.stack(sic).astype(np.float32),
    )
    return out


# ---------------------------------------------------------------------------
# Large-scale filter: projection onto spherical harmonics n <= n_c
# ---------------------------------------------------------------------------
def real_spherical_harmonics(lat_rad: np.ndarray, lon_rad: np.ndarray, n_max: int) -> np.ndarray:
    """Orthonormal real spherical harmonics of degree `<= n_max` at the points, `[N_points, (n_max + 1)^2]`."""
    from scipy.special import sph_harm_y

    theta = np.pi / 2.0 - np.asarray(lat_rad, dtype=np.float64)
    phi = np.mod(np.asarray(lon_rad, dtype=np.float64), 2.0 * np.pi)
    cols = []
    for n in range(n_max + 1):
        cols.append(np.real(sph_harm_y(n, 0, theta, phi)))
        for m in range(1, n + 1):
            y = sph_harm_y(n, m, theta, phi)
            cols += [math.sqrt(2.0) * np.real(y), math.sqrt(2.0) * np.imag(y)]
    return np.stack(cols, axis=1)


def nudging_wavenumber(scale_km: float, n_cells: int) -> int:
    """Largest total wavenumber whose wavelength exceeds `scale_km`, limited to what the mesh resolves."""
    n_scale = int(math.floor(2.0 * math.pi * C.EARTH_RADIUS / (1000.0 * max(float(scale_km), 1.0))))
    return max(1, min(n_scale, int(math.floor(0.7 * math.sqrt(float(n_cells))))))


class LargeScaleFilter:
    """`F x = Y (Y^T W x)` with quadrature weights `W` = cell area / total area * 4 pi (Eq. (10.29))."""

    def __init__(self, lat_rad: torch.Tensor, lon_rad: torch.Tensor, area: torch.Tensor, n_max: int):
        dev = area.device
        y = real_spherical_harmonics(lat_rad.cpu().numpy(), lon_rad.cpu().numpy(), n_max)
        w = (area.double() / area.double().sum() * (4.0 * math.pi)).cpu().numpy()
        self.n_max = int(n_max)
        self.y = torch.as_tensor(y, dtype=torch.float32, device=dev)              # [N, K]
        self.yw = torch.as_tensor(y * w[:, None], dtype=torch.float32, device=dev)  # [N, K]

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Filter `x` `[..., N]` along its last dimension."""
        shp = x.shape
        x2 = x.reshape(-1, shp[-1]).to(torch.float32)
        return ((x2 @ self.yw) @ self.y.T).reshape(shp).to(x.dtype)


# ---------------------------------------------------------------------------
# Nudging state and step
# ---------------------------------------------------------------------------
@dataclass
class NudgingState:
    mirror: ArcoEra5Mirror
    filt: LargeScaleFilter
    tau_s: float
    i_lon0: torch.Tensor       # [N] bilinear corner indices and weights on the ERA5 grid
    i_lon1: torch.Tensor
    i_lat0: torch.Tensor
    i_lat1: torch.Tensor
    w_lon: torch.Tensor
    w_lat: torch.Tensor
    e_east: torch.Tensor       # [3, N] local unit vectors at the cells
    e_north: torch.Tensor
    g_east: torch.Tensor       # [3, lon, lat] local unit vectors on the ERA5 grid
    g_north: torch.Tensor
    nudge_t: bool = True
    nudge_uv: bool = True
    _snap: dict[int, dict[str, torch.Tensor]] = field(default_factory=dict)


def _unit_vectors(lat: torch.Tensor, lon: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    e_e = torch.stack([-torch.sin(lon), torch.cos(lon), torch.zeros_like(lon)], dim=0)
    e_n = torch.stack([-torch.sin(lat) * torch.cos(lon), -torch.sin(lat) * torch.sin(lon), torch.cos(lat)], dim=0)
    return e_e, e_n


def init_nudging(
    mesh,
    data_dir: str,
    tau_hours: float = 1.0,
    scale_km: float = 1000.0,
    variables: str = "u,v,t",
    device: torch.device | None = None,
) -> NudgingState:
    dev = device if device is not None else mesh.lat_cell.device
    mirror = ArcoEra5Mirror(data_dir)
    lat = mesh.lat_cell.to(dev, torch.float64)
    lon = torch.remainder(mesh.lon_cell.to(dev, torch.float64), 2.0 * math.pi)
    dlon, lat0 = math.radians(float(mirror.lon[1] - mirror.lon[0])), math.radians(float(mirror.lat[0]))
    dlat = math.radians(float(mirror.lat[1] - mirror.lat[0]))
    nlon, nlat = mirror.lon.size, mirror.lat.size
    x = lon / dlon
    i0 = torch.floor(x)
    y = torch.clamp((lat - lat0) / dlat, 0.0, nlat - 1.0)
    j0 = torch.clamp(torch.floor(y), max=nlat - 2.0)
    g_lat = torch.as_tensor(np.radians(mirror.lat), device=dev, dtype=torch.float64)
    g_lon = torch.as_tensor(np.radians(mirror.lon), device=dev, dtype=torch.float64)
    g_e, g_n = _unit_vectors(g_lat.unsqueeze(0).expand(nlon, nlat), g_lon.unsqueeze(1).expand(nlon, nlat))
    c_e, c_n = _unit_vectors(lat, lon)
    vs = {v.strip().lower() for v in str(variables).split(",") if v.strip()}
    n_c = nudging_wavenumber(scale_km, int(lat.numel()))
    return NudgingState(
        mirror=mirror,
        filt=LargeScaleFilter(mesh.lat_cell.to(dev), mesh.lon_cell.to(dev), mesh.area_cell.to(dev), n_c),
        tau_s=3600.0 * float(tau_hours),
        i_lon0=i0.long() % nlon, i_lon1=(i0.long() + 1) % nlon,
        i_lat0=j0.long(), i_lat1=j0.long() + 1,
        w_lon=(x - i0).float(), w_lat=(y - j0).float(),
        e_east=c_e.float(), e_north=c_n.float(), g_east=g_e.float(), g_north=g_n.float(),
        nudge_t="t" in vs, nudge_uv=bool({"u", "v"} & vs),
    )


def _bilinear(st: NudgingState, a: torch.Tensor) -> torch.Tensor:
    """`a` `[..., lon, lat]` on the ERA5 grid -> `[..., N]` at the cells."""
    a00 = a[..., st.i_lon0, st.i_lat0]
    a10 = a[..., st.i_lon1, st.i_lat0]
    a01 = a[..., st.i_lon0, st.i_lat1]
    a11 = a[..., st.i_lon1, st.i_lat1]
    wx, wy = st.w_lon, st.w_lat
    return (1.0 - wy) * ((1.0 - wx) * a00 + wx * a10) + wy * ((1.0 - wx) * a01 + wx * a11)


def _snapshot(st: NudgingState, i: int) -> dict[str, torch.Tensor]:
    """ERA5 analysis `i` at the cells, levels ordered upward: `z` [m], `t` [K], `uvw` (Cartesian) `[3, 13, N]`."""
    if i in st._snap:
        return st._snap[i]
    dev = st.w_lon.device
    rd = lambda v: torch.as_tensor(np.ascontiguousarray(st.mirror.read(v, i)[::-1]), device=dev)  # noqa: E731
    out = {"z": _bilinear(st, rd("geopotential")) / C.GRAVITY, "t": _bilinear(st, rd("temperature"))}
    if st.nudge_uv:
        u, v = rd("u_component_of_wind"), rd("v_component_of_wind")
        xyz = u.unsqueeze(0) * st.g_east.unsqueeze(1) + v.unsqueeze(0) * st.g_north.unsqueeze(1)
        out["uvw"] = _bilinear(st, xyz)
    for k in [k for k in st._snap if k not in (i - 1, i, i + 1)]:
        del st._snap[k]
    st._snap[i] = out
    return out


def _vertical_interp(z_ref: torch.Tensor, a: torch.Tensor, z: torch.Tensor, lapse: float | None = None) -> torch.Tensor:
    """Interpolate `a` `[..., L, N]` given on ascending heights `z_ref` `[L, N]` to heights `z` `[K, N]`.

    Above the top it keeps the top value; below the lowest level it keeps that value, or extrapolates with `lapse`.
    """
    zr, zq = z_ref.T.contiguous(), z.T.contiguous()                         # [N, L], [N, K]
    n_l = zr.shape[1]
    j = torch.clamp(torch.searchsorted(zr, zq), 1, n_l - 1)                 # [N, K]
    z0, z1 = torch.gather(zr, 1, j - 1), torch.gather(zr, 1, j)
    w = torch.clamp((zq - z0) / torch.clamp(z1 - z0, min=1.0e-3), 0.0, 1.0)
    lead = a.shape[:-2]
    af = a.reshape(-1, n_l, a.shape[-1]).transpose(1, 2)                    # [B, N, L]
    jj, ww = j.unsqueeze(0).expand(af.shape[0], -1, -1), w.unsqueeze(0)
    out = (1.0 - ww) * torch.gather(af, 2, jj - 1) + ww * torch.gather(af, 2, jj)
    if lapse is not None:
        below = (zq < zr[:, :1]).unsqueeze(0)
        out = torch.where(below, af[:, :, :1] - lapse * (zq - zr[:, :1]).unsqueeze(0), out)
    return out.transpose(1, 2).reshape(*lead, z.shape[0], z.shape[1])


def nudging_increments(
    st: NudgingState, hours: float, z_c: torch.Tensor, t_model: torch.Tensor, u_model: torch.Tensor,
    v_model: torch.Tensor, dt: float,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Filtered relaxation increments `(dT, du_east, dv_north)` over one step `dt` (Eqs. (10.28)-(10.30))."""
    i, w = st.mirror.time_index(hours)
    a, b = _snapshot(st, i), _snapshot(st, i + 1)
    lerp = lambda k: (1.0 - w) * a[k] + w * b[k]  # noqa: E731
    z_ref = lerp("z")
    zc = z_c.to(torch.float32)
    z_top, z_low = z_ref[-1:], z_ref[-2:-1]
    prof = torch.clamp((z_top - zc) / torch.clamp(z_top - z_low, min=1.0), 0.0, 1.0)     # [K, N]
    gain = min(float(dt) / max(st.tau_s, 1.0e-6), 1.0)
    d_t = d_u = d_v = None
    if st.nudge_t:
        t_ref = _vertical_interp(z_ref, lerp("t"), zc, lapse=0.0065)
        d_t = gain * st.filt(prof * (t_ref - t_model.to(torch.float32)))
    if st.nudge_uv:
        uvw_ref = _vertical_interp(z_ref, lerp("uvw"), zc)                                # [3, K, N]
        uvw_mod = u_model.to(torch.float32).unsqueeze(0) * st.e_east.unsqueeze(1) + v_model.to(
            torch.float32
        ).unsqueeze(0) * st.e_north.unsqueeze(1)
        d_xyz = gain * st.filt(prof.unsqueeze(0) * (uvw_ref - uvw_mod))
        d_u = (d_xyz * st.e_east.unsqueeze(1)).sum(0)
        d_v = (d_xyz * st.e_north.unsqueeze(1)).sum(0)
    return d_t, d_u, d_v


def model_hours_since_epoch(calendar, sim_time_sec: float) -> float:
    if str(getattr(calendar, "calendar_type", "gregorian")) != "gregorian":
        raise ValueError("ERA5 nudging needs calendar_type = 'gregorian'")
    cd = calendar.date_at(sim_time_sec)
    return hours_since_epoch(_dt.datetime(cd.year, cd.month, cd.day, cd.hour, cd.minute, cd.second))


def apply_nudging(model, dt: float, sim_time_sec: float) -> None:
    """Relax host winds and temperature (and the embedded CRM by the same increments) toward ERA5 at `sim_time_sec`."""
    from aoba.scvt_ac_grid import add_atmos_cell_wind_increment, get_atmos_cell_winds
    from aoba.thermodynamics import diagnose_pressure_temperature

    st: NudgingState = model.nudging
    atmos, mesh, crm = model.atmos, model.mesh, getattr(model, "crm", None)
    hours = model_hours_since_epoch(model.calendar, sim_time_sec)
    _, _, temp = diagnose_pressure_temperature(atmos.rho_d, atmos.theta_m, atmos.q_v)
    u_c, v_c = get_atmos_cell_winds(mesh, atmos) if st.nudge_uv else (temp, temp)
    d_t, d_u, d_v = nudging_increments(st, hours, atmos.z_c, temp, u_c, v_c, dt)
    if d_t is not None:
        # Heating at constant density: d theta_m / theta_m = (c_v / c_p) dT / T
        d_thm = (atmos.theta_m * (C.CV_D / C.CP_D) * d_t.to(atmos.theta_m.dtype) / torch.clamp(temp, min=100.0))
        atmos.theta_m = atmos.theta_m + d_thm
        if crm is not None and getattr(crm, "theta_m", None) is not None and crm.theta_m.shape[1] == d_thm.shape[1]:
            nk = min(int(crm.theta_m.shape[0]), int(d_thm.shape[0]))
            crm.theta_m[:nk] += d_thm[:nk, :, None, None].to(crm.theta_m.dtype)
    if d_u is not None and d_v is not None:
        # Host winds only: CRM curtains may be rotated, and their means are tied to the host winds each step
        add_atmos_cell_wind_increment(mesh, atmos, d_u.to(atmos.theta_m.dtype), d_v.to(atmos.theta_m.dtype), dt=1.0)
