"""Column mass-budget closure of the stable water isotope step (aoba/water_isotopes.py)."""

from __future__ import annotations

import pytest
import torch

import aoba.water_isotopes as wi
from aoba.surface import SURF_LAND, SURF_OCEAN

NZ = 24


def _columns(nc: int, dtype: torch.dtype = torch.float64, seed: int = 0, cold: float = 0.0) -> dict[str, torch.Tensor]:
    """Random but physically plausible columns; evaporation, rain, snow and vapor changes are independent."""
    g = torch.Generator().manual_seed(seed)
    u = lambda *s: torch.rand(*s, generator=g, dtype=torch.float64)  # noqa: E731
    dz = torch.full((NZ, nc), 700.0, dtype=torch.float64)
    z = torch.cumsum(dz, 0) - 350.0
    temp = 300.0 - cold - 60.0 * u(nc) - 6.0e-3 * z
    qv_old = 0.02 * torch.exp(0.065 * (temp[0] - 300.0)) * torch.exp(-z / 2300.0) * (0.4 + 0.6 * u(NZ, nc))
    r18 = 0.985 - 0.03 * u(NZ, nc)
    f = dict(
        qv_old=qv_old, q_v=qv_old * (0.97 + 0.06 * u(NZ, nc)), q_v_18o=qv_old * r18,
        q_v_hdo=qv_old * (1.01 + 8.0 * (r18 - 1.0)), temp_c=temp, rho_d=1.15 * torch.exp(-z / 8500.0), dz_c=dz,
        t_sfc=temp[0] + 2.0 * u(nc), evap=1.0e-4 * u(nc), rain=6.0e-4 * u(nc) ** 3, snow=1.0e-4 * u(nc) ** 3,
        rh=0.3 + 0.68 * u(nc), u10=14.0 * u(nc), lai=5.0 * u(nc),
    )
    return {k: v.to(dtype) for k, v in f.items()}


def _run(c: dict[str, torch.Tensor], surf: int = SURF_OCEAN, dt: float = 720.0) -> wi.WaterIsotopeState:
    iso = wi.init_water_isotope_state(c["qv_old"])
    iso.q_v_18o, iso.q_v_hdo = c["q_v_18o"].clone(), c["q_v_hdo"].clone()
    nc = c["q_v"].shape[1]
    wi.step_water_isotopes(
        iso, c["q_v"], c["temp_c"], c["rho_d"], c["dz_c"],
        torch.full((nc,), surf, dtype=torch.int32, device=c["q_v"].device), c["t_sfc"],
        c["evap"], c["rain"], c["snow"], dt, rh_sfc=c["rh"], u10_cell=c["u10"], lai_cell=c["lai"], qv_old=c["qv_old"],
        h_ocn=c.get("h_ocn"), mix_m=c.get("mix_m"),
    )
    return iso


def _close_water(c: dict[str, torch.Tensor], dt: float = 720.0) -> None:
    """Scale `q_v` so that the column vapor change is exactly E - P (no condensate storage)."""
    dm = c["rho_d"] * c["dz_c"]
    target = (c["qv_old"] * dm).sum(0) + (c["evap"] - c["rain"] - c["snow"]) * dt
    assert (target > 0.0).all()
    c["q_v"] = c["q_v"] * target / (c["q_v"] * dm).sum(0)


def _exchange(c: dict[str, torch.Tensor], seed: int = 21) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    k_h = 10.0 ** (3.0 * torch.rand(NZ - 1, c["q_v"].shape[1], generator=g, dtype=torch.float64) - 0.5)
    z = torch.cumsum(c["dz_c"], 0) - 0.5 * c["dz_c"]
    return wi.turbulent_exchange_mass(k_h.to(z), c["q_v"], c["rho_d"], z, 720.0)


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("surf", [SURF_OCEAN, SURF_LAND])
def test_precipitation_removes_exactly_what_vapor_loses(surf: int, mixed: bool) -> None:
    c = _columns(256, cold=10.0)
    if mixed:
        c["mix_m"] = _exchange(c)
    c["evap"] = torch.zeros_like(c["evap"])
    c["rain"], c["snow"] = 0.1 * c["rain"], 0.1 * c["snow"]
    _close_water(c)
    iso = _run(c, surf)
    dm = c["rho_d"] * c["dz_c"]
    p = (c["rain"] + c["snow"]) * 720.0
    wet = (c["rain"] + c["snow"]) > 1.0e-8
    for q0, q1, dp in (
        (c["q_v_18o"], iso.q_v_18o, iso.d18o_precip_permil), (c["q_v_hdo"], iso.q_v_hdo, iso.dd_precip_permil)
    ):
        lost = ((q0 - q1) * dm).sum(0)
        assert (lost - p * (1.0 + dp * 1.0e-3))[wet].abs().max() < 1.0e-9  # [kg m^-2]


@pytest.mark.parametrize("sst_based", [False, True])
def test_evaporation_mixed_aloft_is_fully_credited(sst_based: bool) -> None:
    """Ocean evaporation carried above the lowest layer must add R_evap * E (this used to leak heavy isotopes)."""
    c = _columns(128)
    c["rain"], c["snow"] = torch.zeros_like(c["rain"]), torch.zeros_like(c["snow"])
    dt, dm = 720.0, c["rho_d"] * c["dz_c"]
    q = c["qv_old"].clone()
    q[:4] += c["evap"] * dt / dm[:4].sum(0)
    c["q_v"] = q
    if sst_based:
        c["h_ocn"] = 0.55 * c["rh"]
    iso = _run(c)
    _, _, a18, ad = wi.equilibrium_fractionation_factors(c["t_sfc"])
    h = c["h_ocn"].clamp(0.05, 0.94) if sst_based else c["rh"].clamp(0.25, 0.94)
    u10 = c["u10"]
    k18 = torch.where(u10 < 7.0, torch.full_like(u10, wi.K_KIN_18O_SMOOTH), (0.000285 * u10 + 0.00082).clamp(0.0028, 0.012))
    for q0, q1, a, k in ((c["q_v_18o"], iso.q_v_18o, a18, k18), (c["q_v_hdo"], iso.q_v_hdo, ad, 0.88 * k18)):
        r_evap = (1.0 / a - h * q1[0] / q[0]) / (1.0 - h).clamp(min=0.06) * (1.0 - k)
        gained = ((q1 - q0) * dm).sum(0)
        assert (gained - r_evap * c["evap"] * dt).abs().max() < 1.0e-9  # [kg m^-2]


def test_ocean_humidity_is_the_ratio_that_drives_bulk_evaporation() -> None:
    from aoba import constants as C
    from aoba.thermodynamics import esat_liquid

    t_ocn = torch.tensor([300.0, 271.35], dtype=torch.float64)
    t_air = torch.tensor([300.0, 253.15], dtype=torch.float64)  # the second column is a cold-air outbreak
    p0, rho = torch.full((2,), 9.95e4, dtype=torch.float64), torch.full((2,), 1.2, dtype=torch.float64)
    dz = torch.full((2,), 80.0, dtype=torch.float64)
    ps = p0 + 0.5 * C.GRAVITY * rho * dz
    q_s = 0.98 * C.EPS_WATER * esat_liquid(t_ocn) / (ps - esat_liquid(t_ocn))
    q_air = 0.7 * C.EPS_WATER * esat_liquid(t_air) / (p0 - esat_liquid(t_air))
    h = wi.ocean_surface_humidity(q_air, t_ocn, p0, rho, dz)
    assert torch.allclose(h, q_air / q_s, rtol=1.0e-3)
    assert 0.68 < float(h[0]) < 0.75 and float(h[1]) < 0.25  # air RH is 0.7 in both columns


def test_ocean_humidity_leaves_land_unchanged_and_raises_dexcess() -> None:
    c = _columns(128, seed=11)
    c["rain"], c["snow"] = torch.zeros_like(c["rain"]), torch.zeros_like(c["snow"])
    c["rh"] = torch.full_like(c["rh"], 0.7)
    land, ocean = _run(c, SURF_LAND), _run(c)
    c["h_ocn"] = torch.full_like(c["rh"], 0.35)
    land_h, ocean_h = _run(c, SURF_LAND), _run(c)
    assert torch.equal(land.q_v_18o, land_h.q_v_18o) and torch.equal(land.q_v_hdo, land_h.q_v_hdo)
    dex = lambda s: 1000.0 * (s.q_v_hdo[0] / c["q_v"][0] - 8.0 * s.q_v_18o[0] / c["q_v"][0] + 7.0)  # noqa: E731
    assert float((dex(ocean_h) - dex(ocean)).mean()) > 0.0


def test_unit_ratio_is_preserved_without_fractionation(monkeypatch: pytest.MonkeyPatch) -> None:
    def ones(t: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return (torch.ones_like(t),) * 4

    monkeypatch.setattr(wi, "equilibrium_fractionation_factors", ones)
    for name in ("K_KIN_18O_SMOOTH", "K_KIN_18O_SOIL", "K_KIN_D_OVER_18"):
        monkeypatch.setattr(wi, name, 0.0)
    for name in ("KAPPA_DROP_18O", "KAPPA_DROP_HDO"):
        monkeypatch.setattr(wi, name, 1.0)
    c = _columns(256, seed=3)
    c["u10"] = torch.full_like(c["u10"], 5.0)
    c["q_v_18o"], c["q_v_hdo"] = c["qv_old"].clone(), c["qv_old"].clone()
    c["mix_m"] = _exchange(c)
    iso = _run(c)
    assert (iso.q_v_18o / c["q_v"] - 1.0).abs().max() < 1.0e-9
    assert (iso.q_v_hdo / c["q_v"] - 1.0).abs().max() < 1.0e-9


def test_turbulent_exchange_reproduces_mynn_mixing_of_a_tracer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without sources or phase change, isotopes must follow exactly the tracer that MYNN itself would diffuse."""
    import aoba.turbulence as tb

    monkeypatch.setattr(tb, "can_use_crm_metal", lambda *a, **k: False)
    c = _columns(64, seed=13)
    nc, zero = 64, torch.zeros(64, dtype=torch.float64)
    dz = c["dz_c"] * 0.1  # 70 m layers so that the boundary layer mixes strongly
    z_w = torch.cat([torch.zeros(1, nc, dtype=torch.float64), torch.cumsum(dz, 0)], 0)
    z_c = 0.5 * (z_w[1:] + z_w[:-1])
    q0, q18 = c["qv_old"], c["q_v_18o"]
    theta_m = (300.0 + 2.0e-3 * z_c) * (1.0 + 1.6078 * q0)
    wind = 4.0 * torch.log1p(z_c / 0.1)
    kw = dict(
        rho_d=c["rho_d"], u=wind, v=0.2 * wind, theta_m_c=theta_m, q_c=0.0 * q0, q_i=0.0 * q0,
        qke=torch.full_like(q0, 2.0), z_c=z_c, z_w=z_w, dz_c=dz, u_star=zero + 0.4, sfc_buoy_flux=zero + 3.0e-3,
        tau_x_sfc=zero - 0.1, tau_y_sfc=zero, shf_sfc=zero + 50.0, evap_sfc=zero, dt=720.0,
        return_hydrometeors=True, do_sat_adj=False,
    )
    res = tb.step_mynn_level25(q_n=q0, q_v=q0, **kw)
    k_h, q1 = res[6], res[7]
    assert float(k_h.max()) > 10.0 and float((q1 / q0 - 1.0).abs().max()) > 0.05

    # Reference: diffuse the heavy vapor with the same K_h and discretization (dense backward Euler)
    cf = 720.0 * 0.5 * (c["rho_d"][1:] + c["rho_d"][:-1]) * k_h / (z_c[1:] - z_c[:-1])
    m = c["rho_d"] * dz
    a = torch.diag_embed(m.T.clone())
    for k in range(NZ - 1):
        a[:, k, k] += cf[k]; a[:, k + 1, k + 1] += cf[k]
        a[:, k, k + 1] -= cf[k]; a[:, k + 1, k] -= cf[k]
    ref = torch.linalg.solve(a, (m * q18).T.unsqueeze(-1)).squeeze(-1).T
    assert (torch.linalg.solve(a, (m * q0).T.unsqueeze(-1)).squeeze(-1).T / q1 - 1.0).abs().max() < 1.0e-9

    iso = wi.init_water_isotope_state(q0)
    iso.q_v_18o = q18.clone()
    wi.step_water_isotopes(
        iso, q1, c["temp_c"], c["rho_d"], dz, torch.full((nc,), SURF_OCEAN), c["t_sfc"], zero, zero, zero, 720.0,
        qv_old=q0, mix_m=wi.turbulent_exchange_mass(k_h, q1, c["rho_d"], z_c, 720.0),
    )
    assert (iso.q_v_18o / ref - 1.0).abs().max() < 1.0e-6


def test_ratios_stay_positive_and_moderate_for_random_columns() -> None:
    c = _columns(2048, seed=5)
    c["evap"] = c["evap"] - 2.0e-5  # includes dew
    for surf in (SURF_OCEAN, SURF_LAND):
        iso = _run(c, surf)
        r18, rd = iso.q_v_18o / c["q_v"], iso.q_v_hdo / c["q_v"]
        assert 0.85 < float(r18.min()) and float(r18.max()) < 1.03
        assert 0.3 < float(rd.min()) and float(rd.max()) < 1.2


@pytest.mark.skipif(not (torch.cuda.is_available() or torch.backends.mps.is_available()), reason="needs a GPU")
@pytest.mark.parametrize("surf", [SURF_OCEAN, SURF_LAND])
@pytest.mark.parametrize("with_old", [True, False])
@pytest.mark.parametrize("with_new", [True, False])
def test_gpu_kernel_matches_pytorch(surf: int, with_old: bool, with_new: bool) -> None:
    from aoba.kernels import can_use_crm_metal

    dev = "cuda" if torch.cuda.is_available() else "mps"
    c = _columns(512, dtype=torch.float32, seed=7)
    c["evap"] = c["evap"] - 2.0e-5
    if not can_use_crm_metal(c["q_v"].to(dev)):
        pytest.skip("GPU kernels unavailable")
    if not with_old:
        c["q_v"] = c["qv_old"].clone()
    mix = _exchange(c)
    ref, gpu = wi.init_water_isotope_state(c["q_v"]), wi.init_water_isotope_state(c["q_v"].to(dev))
    for iso, d in ((ref, "cpu"), (gpu, dev)):
        x = {k: v.to(d) for k, v in c.items()}
        iso.q_v_18o, iso.q_v_hdo = x["q_v_18o"].clone(), x["q_v_hdo"].clone()
        wi.step_water_isotopes(
            iso, x["q_v"], x["temp_c"], x["rho_d"], x["dz_c"], torch.full((512,), surf, dtype=torch.int32, device=d),
            x["t_sfc"], x["evap"], x["rain"], x["snow"], 720.0, rh_sfc=x["rh"], u10_cell=x["u10"], lai_cell=x["lai"],
            qv_old=x["qv_old"] if with_old else None, h_ocn=0.55 * x["rh"] if with_new else None,
            mix_m=mix.to(x["rh"]) if with_new else None,
        )
    assert (1000.0 * (gpu.q_v_18o.cpu() - ref.q_v_18o) / c["q_v"]).abs().max() < 0.01
    assert (1000.0 * (gpu.q_v_hdo.cpu() - ref.q_v_hdo) / c["q_v"]).abs().max() < 0.02
    assert (gpu.d18o_precip_permil.cpu() - ref.d18o_precip_permil).abs().max() < 0.01
    assert (gpu.dd_precip_permil.cpu() - ref.dd_precip_permil).abs().max() < 0.05
    assert (gpu.d18o_snow_permil.cpu() - ref.d18o_snow_permil).abs().max() < 0.01


def test_raindrop_exchange_cannot_drive_a_depleted_layer_negative() -> None:
    nc, f64 = 20000, torch.float64
    g = torch.Generator().manual_seed(4)
    u = lambda *s: torch.rand(*s, generator=g, dtype=f64)  # noqa: E731
    dz = torch.full((12, nc), 250.0, dtype=f64)
    q = 10.0 ** (-5.0 + 3.0 * u(nc)) * torch.exp(-(torch.cumsum(dz, 0) - 125.0) / 2000.0)
    ratio, rho, zero = 0.02 + 0.88 * u(12, nc), torch.full_like(q, 1.2), torch.zeros(nc, dtype=f64)
    iso = wi.init_water_isotope_state(q)
    iso.q_v_hdo, iso.q_v_18o = q * ratio, q * ratio**0.125
    rain = 60.0 / 86400.0 * u(nc)
    wi.step_water_isotopes(
        iso, q, (268.0 + 15.0 * u(nc)).expand(12, nc).clone(), rho, dz, torch.full((nc,), SURF_OCEAN), zero + 275.0,
        zero, rain, zero, 720.0, rh_sfc=0.2 + 0.7 * u(nc), u10_cell=10.0 * u(nc), qv_old=q,
    )
    assert float((iso.q_v_hdo / q).min()) > 0.0 and float((iso.q_v_18o / q).min()) > 0.0


def test_ratio_limiter_is_bounded_and_conserves_every_column() -> None:
    from aoba.scvt_dynamics import limit_tracer_ratio_caas
    from aoba.scvt_mesh import build_scvt_mesh

    mesh = build_scvt_mesh(2, device="cpu", use_earth2014=False)
    nc = int(mesh.area_cell.shape[0])
    g = torch.Generator().manual_seed(1)
    u = lambda *s: torch.rand(*s, generator=g, dtype=torch.float64)  # noqa: E731
    ref_prev = 10.0 ** (-2.0 - 3.0 * u(NZ, nc))
    r_prev = 0.97 + 0.02 * u(2, NZ, nc)
    ref = ref_prev * (0.9 + 0.2 * u(NZ, nc))
    mass = 100.0 + 700.0 * u(NZ, nc)

    # A uniform ratio passes through untouched
    out = limit_tracer_ratio_caas(mesh, 0.98 * ref.expand(2, -1, -1), ref, 0.98 * ref_prev.expand(2, -1, -1), ref_prev, mass)
    assert (out / ref - 0.98).abs().max() < 1.0e-12

    # Limiter noise in the driest cells is removed without changing any column inventory
    noise = torch.where(ref < 1.0e-4, 0.3 * (u(2, NZ, nc) - 0.5), torch.zeros(2, NZ, nc, dtype=torch.float64))
    raw = (r_prev + noise) * ref
    out = limit_tracer_ratio_caas(mesh, raw, ref, r_prev * ref_prev, ref_prev, mass)
    ratio = out / ref
    assert 0.97 - 1.0e-9 < float(ratio.min()) and float(ratio.max()) < 0.99 + 1.0e-9
    col_raw, col_out = (raw * mass).sum(1), (out * mass).sum(1)
    assert ((col_out - col_raw) / col_raw).abs().max() < 1.0e-12

    # Columns that lost more than the limiter can return stay positive and still conserve mass
    r_low = torch.full((2, NZ, nc), 0.9, dtype=torch.float64)
    r_low[:, :2] = 0.02  # only the layers next to these have any room left to give mass back
    raw = 0.5 * r_low * ref
    out = limit_tracer_ratio_caas(mesh, raw, ref, r_low * ref_prev, ref_prev, mass)
    col_raw, col_out = (raw * mass).sum(1), (out * mass).sum(1)
    assert float(out.min()) > 0.0 and ((col_out - col_raw) / col_raw).abs().max() < 1.0e-12
