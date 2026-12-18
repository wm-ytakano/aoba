"""Large-scale ERA5 nudging (`aoba.era5_nudging`): filter, interpolation, relaxation and the model step."""

from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

import aoba.era5_nudging as en
from aoba import constants as C
from aoba.scvt_mesh import build_scvt_mesh

LEV = np.array([50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000])
LAT = np.linspace(-90.0, 90.0, 121)
LON = np.arange(240) * 1.5


@pytest.fixture(scope="module")
def mesh():
    return build_scvt_mesh(3, use_earth2014=False)


def _z_of_level(p_hpa: np.ndarray) -> np.ndarray:
    return 7000.0 * np.log(1000.0 / p_hpa) + 100.0   # [m], a smooth isothermal-like profile


def _write_mirror(root: Path, t_offset: tuple[float, float] = (0.0, 4.0), u0: float = 10.0) -> None:
    """Synthetic 2-chunk mirror: T = 250 K + offset (per analysis), solid-body wind u = u0 cos(lat), v = 0."""
    import numcodecs

    codec = numcodecs.Blosc(cname="lz4", clevel=5, shuffle=1)
    n_t, ch = 16, 8
    hours = 24.0 + 6.0 * np.arange(n_t)
    meta: dict[str, dict] = {".zgroup": {"zarr_format": 2}}

    def arr(name: str, data: np.ndarray, chunks: tuple[int, ...], dims: list[str]) -> None:
        meta[f"{name}/.zarray"] = {
            "shape": list(data.shape), "chunks": list(chunks), "dtype": data.dtype.str, "compressor": codec.get_config(),
            "filters": None, "fill_value": None, "order": "C", "zarr_format": 2,
        }
        meta[f"{name}/.zattrs"] = {"_ARRAY_DIMENSIONS": dims}
        (root / name).mkdir(parents=True, exist_ok=True)
        nd = data.ndim
        for ic in range((data.shape[0] + chunks[0] - 1) // chunks[0]):
            key = str(ic) if nd == 1 else ".".join([str(ic)] + ["0"] * (nd - 1))
            (root / name / key).write_bytes(codec.encode(np.ascontiguousarray(data[ic * chunks[0]:(ic + 1) * chunks[0]])))

    arr("latitude", LAT, (121,), ["latitude"])
    arr("longitude", LON, (240,), ["longitude"])
    arr("level", LEV.astype("<i8"), (13,), ["level"])
    arr("time", hours.astype("<i8"), (n_t,), ["time"])
    shape = (n_t, 13, 240, 121)
    z = np.broadcast_to(_z_of_level(LEV)[None, :, None, None] * C.GRAVITY, shape).astype("<f4")
    off = np.where(np.arange(n_t) % 2 == 0, t_offset[0], t_offset[1])
    t = np.broadcast_to(250.0 + off[:, None, None, None], shape).astype("<f4")
    u = np.broadcast_to(u0 * np.cos(np.radians(LAT))[None, None, None, :], shape).astype("<f4")
    dims = ["time", "level", "longitude", "latitude"]
    arr("geopotential", z, (ch, 13, 240, 121), dims)
    arr("temperature", t, (ch, 13, 240, 121), dims)
    arr("u_component_of_wind", u, (ch, 13, 240, 121), dims)
    arr("v_component_of_wind", np.zeros(shape, "<f4"), (ch, 13, 240, 121), dims)
    sst = np.broadcast_to((300.0 - 30.0 * np.sin(np.radians(LAT)) ** 2)[None, None, :], (n_t, 240, 121)).astype("<f4")
    arr("sea_surface_temperature", sst, (ch, 240, 121), ["time", "longitude", "latitude"])
    arr("sea_ice_cover", np.zeros((n_t, 240, 121), "<f4"), (ch, 240, 121), ["time", "longitude", "latitude"])
    (root / ".zmetadata").write_text(json.dumps({"metadata": meta, "zarr_consolidated_format": 1}))


def test_filter_keeps_large_scales_and_removes_small_ones(mesh) -> None:
    filt = en.LargeScaleFilter(mesh.lat_cell, mesh.lon_cell, mesh.area_cell, 8)
    y = en.real_spherical_harmonics(mesh.lat_cell.numpy(), mesh.lon_cell.numpy(), 24)
    low, high = torch.as_tensor(y[:, [3, 20, 70]].T, dtype=torch.float32), torch.as_tensor(y[:, [500, 600]].T, dtype=torch.float32)
    assert ((filt(low) - low).norm(dim=1) / low.norm(dim=1)).max() < 2.0e-3
    assert (filt(high).norm(dim=1) / high.norm(dim=1)).max() < 3.0e-2
    x = torch.randn(4, mesh.lat_cell.numel())
    assert ((filt(filt(x)) - filt(x)).norm() / filt(x).norm()) < 1.0e-2   # a projection


def test_cutoff_follows_the_scale_and_the_mesh() -> None:
    assert en.nudging_wavenumber(1000.0, 40962) == 40   # 2 pi R / 1000 km
    assert en.nudging_wavenumber(1000.0, 2562) == 35    # limited by the mesh
    assert en.nudging_wavenumber(4000.0, 40962) == 10


def test_vertical_interpolation() -> None:
    z_ref = torch.tensor([[100.0], [1000.0], [5000.0]])
    a = torch.tensor([[[1.0], [10.0], [50.0]]])
    z = torch.tensor([[0.0], [550.0], [3000.0], [9000.0]])
    out = en._vertical_interp(z_ref, a, z)[0, :, 0]
    assert torch.allclose(out, torch.tensor([1.0, 5.5, 30.0, 50.0]))
    lap = en._vertical_interp(z_ref, a, z, lapse=0.01)[0, :, 0]
    assert abs(float(lap[0]) - 2.0) < 1.0e-5   # 100 m below the lowest level with -0.01 K/m


def test_increments_relax_toward_the_interpolated_analysis(mesh, tmp_path) -> None:
    _write_mirror(tmp_path)
    st = en.init_nudging(mesh, str(tmp_path), tau_hours=2.0, scale_km=1000.0)
    nc, nz = mesh.lat_cell.numel(), 20
    z_c = torch.linspace(200.0, 25000.0, nz).unsqueeze(1).expand(nz, nc)  # above the lowest analysis level
    t_mod = torch.full((nz, nc), 250.0)
    zero = torch.zeros(nz, nc)
    hours = 24.0 + 6.0 * 2 + 1.5            # a quarter of the way from an analysis with +0 K to one with +4 K
    d_t, d_u, d_v = en.nudging_increments(st, hours, z_c, t_mod, zero, zero, 720.0)
    gain = 720.0 / 7200.0
    z_top, z_low = _z_of_level(np.array([50.0]))[0], _z_of_level(np.array([100.0]))[0]
    prof = torch.clamp((z_top - z_c) / (z_top - z_low), 0.0, 1.0)
    assert (d_t - gain * 1.0 * prof).abs().max() < 2.0e-3
    u_exp = gain * 10.0 * torch.cos(mesh.lat_cell).unsqueeze(0) * prof
    assert (d_u - u_exp).abs().max() < 0.02 * gain * 10.0   # quadrature of the coarse test mesh
    assert d_v.abs().max() < 0.02 * gain * 10.0
    assert d_t[-1].abs().max() < 1.0e-6     # above 50 hPa nothing is nudged


def test_amip_npz_from_the_mirror(tmp_path) -> None:
    _write_mirror(tmp_path)
    m = en.ArcoEra5Mirror(tmp_path)
    out = en.build_amip_npz(m, dt.date(1959, 1, 2), dt.date(1959, 1, 4), tmp_path / "sst.npz")
    with np.load(out) as d:
        assert d["sst_k"].shape == (3, 121, 240)
        assert abs(float(d["time_yr"][0]) - (1959.0 + 1.5 / 365.0)) < 1.0e-9
        assert abs(float(d["sst_k"][0, 60, 0]) - 300.0) < 1.0e-4


def test_missing_chunks_and_calendars_are_reported(tmp_path) -> None:
    _write_mirror(tmp_path)
    m = en.ArcoEra5Mirror(tmp_path)
    (tmp_path / "temperature" / "1.0.0.0").unlink()
    with pytest.raises(FileNotFoundError, match="lacks temperature"):
        m.read("temperature", 9)

    class Cal:
        calendar_type = "noleap"

    with pytest.raises(ValueError, match="gregorian"):
        en.model_hours_since_epoch(Cal(), 0.0)


def test_temperature_increment_is_applied_at_constant_density(mesh, tmp_path, monkeypatch) -> None:
    """`apply_nudging` changes theta_m so that the diagnosed temperature moves by the increment, density fixed."""
    from types import SimpleNamespace

    from aoba.thermodynamics import diagnose_pressure_temperature

    _write_mirror(tmp_path)
    nc, nz = mesh.lat_cell.numel(), 12
    st = en.init_nudging(mesh, str(tmp_path), tau_hours=50.0, variables="t")  # small increments: linear regime
    rho = torch.linspace(1.1, 0.2, nz).unsqueeze(1).expand(nz, nc).contiguous().double()
    qv = torch.full((nz, nc), 2.0e-3, dtype=torch.float64)
    thm = (300.0 + torch.linspace(0.0, 40.0, nz)).unsqueeze(1).expand(nz, nc).contiguous().double()
    atmos = SimpleNamespace(rho_d=rho, theta_m=thm.clone(), q_v=qv, z_c=torch.linspace(50.0, 15000.0, nz).unsqueeze(1).expand(nz, nc))
    crm_thm = thm[:, :, None, None].repeat(1, 1, 1, 4).clone()
    model = SimpleNamespace(nudging=st, atmos=atmos, mesh=mesh, calendar=None, crm=SimpleNamespace(theta_m=crm_thm.clone()))
    monkeypatch.setattr(en, "model_hours_since_epoch", lambda cal, t: 24.0 + 6.0)
    _, _, t0 = diagnose_pressure_temperature(rho, thm, qv)
    d_t, _, _ = en.nudging_increments(st, 30.0, atmos.z_c, t0, t0, t0, 720.0)
    en.apply_nudging(model, 720.0, 0.0)
    _, _, t1 = diagnose_pressure_temperature(atmos.rho_d, atmos.theta_m, qv)
    assert ((t1 - t0) - d_t.double()).abs().max() < 1.0e-2 * float(d_t.abs().max())   # first order in dT / T
    assert torch.allclose(model.crm.theta_m - crm_thm, (atmos.theta_m - thm)[:, :, None, None].expand_as(crm_thm))
