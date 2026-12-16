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
    qn_old = 0.02 * torch.exp(0.065 * (temp[0] - 300.0)) * torch.exp(-z / 2300.0) * (0.4 + 0.6 * u(NZ, nc))
    r18 = 0.985 - 0.03 * u(NZ, nc)
    f = dict(
        qn_old=qn_old, q_n=qn_old * (0.97 + 0.06 * u(NZ, nc)), q_n_18o=qn_old * r18,
        q_n_hdo=qn_old * (1.01 + 8.0 * (r18 - 1.0)), temp_c=temp, rho_d=1.15 * torch.exp(-z / 8500.0), dz_c=dz,
        t_sfc=temp[0] + 2.0 * u(nc), evap=1.0e-4 * u(nc), rain=6.0e-4 * u(nc) ** 3, snow=1.0e-4 * u(nc) ** 3,
        rh=0.3 + 0.68 * u(nc), u10=14.0 * u(nc), lai=5.0 * u(nc),
    )
    return {k: v.to(dtype) for k, v in f.items()}


def _run(c: dict[str, torch.Tensor], surf: int = SURF_OCEAN, dt: float = 720.0) -> wi.WaterIsotopeState:
    iso = wi.init_water_isotope_state(c["qn_old"])
    iso.q_n_18o, iso.q_n_hdo = c["q_n_18o"].clone(), c["q_n_hdo"].clone()
    nc = c["q_n"].shape[1]
    wi.step_water_isotopes(
        iso, c["q_n"], c["temp_c"], c["rho_d"], c["dz_c"],
        torch.full((nc,), surf, dtype=torch.int32, device=c["q_n"].device), c["t_sfc"],
        c["evap"], c["rain"], c["snow"], dt, rh_sfc=c["rh"], u10_cell=c["u10"], lai_cell=c["lai"], qn_old=c["qn_old"],
        h_ocn=c.get("h_ocn"), mix_m=c.get("mix_m"),
    )
    return iso


def _close_water(c: dict[str, torch.Tensor], dt: float = 720.0) -> None:
    """Scale `q_n` so that the column water change is exactly E - P (no storage of suspended precipitation)."""
    dm = c["rho_d"] * c["dz_c"]
    target = (c["qn_old"] * dm).sum(0) + (c["evap"] - c["rain"] - c["snow"]) * dt
    assert (target > 0.0).all()
    c["q_n"] = c["q_n"] * target / (c["q_n"] * dm).sum(0)


def _exchange(c: dict[str, torch.Tensor], seed: int = 21) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    k_h = 10.0 ** (3.0 * torch.rand(NZ - 1, c["q_n"].shape[1], generator=g, dtype=torch.float64) - 0.5)
    z = torch.cumsum(c["dz_c"], 0) - 0.5 * c["dz_c"]
    return wi.turbulent_exchange_mass(k_h.to(z), c["q_n"], c["rho_d"], z, 720.0)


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
        (c["q_n_18o"], iso.q_n_18o, iso.d18o_precip_permil), (c["q_n_hdo"], iso.q_n_hdo, iso.dd_precip_permil)
    ):
        lost = ((q0 - q1) * dm).sum(0)
        assert (lost - p * (1.0 + dp * 1.0e-3))[wet].abs().max() < 1.0e-9  # [kg m^-2]


@pytest.mark.parametrize("sst_based", [False, True])
def test_evaporation_mixed_aloft_is_fully_credited(sst_based: bool) -> None:
    """Ocean evaporation carried above the lowest layer must add R_evap * E (this used to leak heavy isotopes)."""
    c = _columns(128)
    c["rain"], c["snow"] = torch.zeros_like(c["rain"]), torch.zeros_like(c["snow"])
    dt, dm = 720.0, c["rho_d"] * c["dz_c"]
    q = c["qn_old"].clone()
    q[:4] += c["evap"] * dt / dm[:4].sum(0)
    c["q_n"] = q
    if sst_based:
        c["h_ocn"] = 0.55 * c["rh"]
    iso = _run(c)
    _, _, a18, ad = wi.equilibrium_fractionation_factors(c["t_sfc"])
    h = c["h_ocn"].clamp(0.05, 0.94) if sst_based else c["rh"].clamp(0.25, 0.94)
    u10 = c["u10"]
    k18 = torch.where(u10 < 7.0, torch.full_like(u10, wi.K_KIN_18O_SMOOTH), (0.000285 * u10 + 0.00082).clamp(0.0028, 0.012))
    for q0, q1, a, k in ((c["q_n_18o"], iso.q_n_18o, a18, k18), (c["q_n_hdo"], iso.q_n_hdo, ad, 0.88 * k18)):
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
    assert torch.equal(land.q_n_18o, land_h.q_n_18o) and torch.equal(land.q_n_hdo, land_h.q_n_hdo)
    dex = lambda s: 1000.0 * (s.q_n_hdo[0] / c["q_n"][0] - 8.0 * s.q_n_18o[0] / c["q_n"][0] + 7.0)  # noqa: E731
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
    c["q_n_18o"], c["q_n_hdo"] = c["qn_old"].clone(), c["qn_old"].clone()
    c["mix_m"] = _exchange(c)
    iso = _run(c)
    assert (iso.q_n_18o / c["q_n"] - 1.0).abs().max() < 1.0e-9
    assert (iso.q_n_hdo / c["q_n"] - 1.0).abs().max() < 1.0e-9


def test_turbulent_exchange_reproduces_mynn_mixing_of_a_tracer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without sources or phase change, isotopes must follow exactly the tracer that MYNN itself would diffuse."""
    import aoba.turbulence as tb

    monkeypatch.setattr(tb, "can_use_crm_metal", lambda *a, **k: False)
    c = _columns(64, seed=13)
    nc, zero = 64, torch.zeros(64, dtype=torch.float64)
    dz = c["dz_c"] * 0.1  # 70 m layers so that the boundary layer mixes strongly
    z_w = torch.cat([torch.zeros(1, nc, dtype=torch.float64), torch.cumsum(dz, 0)], 0)
    z_c = 0.5 * (z_w[1:] + z_w[:-1])
    q0, q18 = c["qn_old"], c["q_n_18o"]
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
    iso.q_n_18o = q18.clone()
    wi.step_water_isotopes(
        iso, q1, c["temp_c"], c["rho_d"], dz, torch.full((nc,), SURF_OCEAN), c["t_sfc"], zero, zero, zero, 720.0,
        qn_old=q0, mix_m=wi.turbulent_exchange_mass(k_h, q1, c["rho_d"], z_c, 720.0),
    )
    assert (iso.q_n_18o / ref - 1.0).abs().max() < 1.0e-6


def test_ratios_stay_positive_and_moderate_for_random_columns() -> None:
    c = _columns(2048, seed=5)
    c["evap"] = c["evap"] - 2.0e-5  # includes dew
    for surf in (SURF_OCEAN, SURF_LAND):
        iso = _run(c, surf)
        r18, rd = iso.q_n_18o / c["q_n"], iso.q_n_hdo / c["q_n"]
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
    if not can_use_crm_metal(c["q_n"].to(dev)):
        pytest.skip("GPU kernels unavailable")
    if not with_old:
        c["q_n"] = c["qn_old"].clone()
    mix = _exchange(c)
    ref, gpu = wi.init_water_isotope_state(c["q_n"]), wi.init_water_isotope_state(c["q_n"].to(dev))
    for iso, d in ((ref, "cpu"), (gpu, dev)):
        x = {k: v.to(d) for k, v in c.items()}
        iso.q_n_18o, iso.q_n_hdo = x["q_n_18o"].clone(), x["q_n_hdo"].clone()
        wi.step_water_isotopes(
            iso, x["q_n"], x["temp_c"], x["rho_d"], x["dz_c"], torch.full((512,), surf, dtype=torch.int32, device=d),
            x["t_sfc"], x["evap"], x["rain"], x["snow"], 720.0, rh_sfc=x["rh"], u10_cell=x["u10"], lai_cell=x["lai"],
            qn_old=x["qn_old"] if with_old else None, h_ocn=0.55 * x["rh"] if with_new else None,
            mix_m=mix.to(x["rh"]) if with_new else None,
        )
    assert (1000.0 * (gpu.q_n_18o.cpu() - ref.q_n_18o) / c["q_n"]).abs().max() < 0.01
    assert (1000.0 * (gpu.q_n_hdo.cpu() - ref.q_n_hdo) / c["q_n"]).abs().max() < 0.02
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
    iso.q_n_hdo, iso.q_n_18o = q * ratio, q * ratio**0.125
    rain = 60.0 / 86400.0 * u(nc)
    wi.step_water_isotopes(
        iso, q, (268.0 + 15.0 * u(nc)).expand(12, nc).clone(), rho, dz, torch.full((nc,), SURF_OCEAN), zero + 275.0,
        zero, rain, zero, 720.0, rh_sfc=0.2 + 0.7 * u(nc), u10_cell=10.0 * u(nc), qn_old=q,
    )
    assert float((iso.q_n_hdo / q).min()) > 0.0 and float((iso.q_n_18o / q).min()) > 0.0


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


def test_precip_weighted_monthly_means() -> None:
    """Summed steps give sum(P delta)/sum(P): wet steps dominate, dry-step values are ignored, dry cells are NaN."""
    iso = wi.init_water_isotope_state(torch.ones((2, 3), dtype=torch.float64))
    d18 = torch.tensor([[-4.0, -30.0, -5.0], [-20.0, -10.0, -5.0], [99.0, 99.0, 99.0]], dtype=torch.float64)
    dd = 8.0 * d18 + torch.tensor([[10.0], [20.0], [0.0]], dtype=torch.float64)
    p = torch.tensor([[3.0e-4, 1.0e-5, 0.0], [1.0e-4, 1.0e-5, 0.0], [0.0, 1.0e-9, 0.0]], dtype=torch.float64)
    sums: dict[str, torch.Tensor] = {}
    for k in range(3):
        iso.d18o_precip_permil, iso.dd_precip_permil = d18[k], dd[k]
        for name, v in wi.precip_isotope_step_terms(iso, p[k]).items():
            sums[name] = sums.get(name, 0.0) + v
    out = wi.precip_weighted_isotope_means(sums, 3)
    f64 = lambda *v: torch.tensor(v, dtype=torch.float64)  # noqa: E731
    torch.testing.assert_close(out["d18o_precip_pw_permil"][:2], f64(-8.0, -20.0))
    torch.testing.assert_close(out["dexcess_precip_pw_permil"][:2], f64(12.5, 15.0))
    torch.testing.assert_close(out["precip_iso_mm_day"], f64(4.0e-4, 2.0e-5, 0.0) * 86400.0 / 3.0)
    assert torch.isnan(out["d18o_precip_pw_permil"][2]) and torch.isnan(out["dd_precip_pw_permil"][2])


# --- Isotopes carried by the host closure's own convection, condensation and rain (`water_flux`) ---


def _closure(nc: int, dtype: torch.dtype = torch.float64, dev: str = "cpu", seed: int = 0, want_flux: bool = True, q_p: float = 2.0e-4):
    """Run the real host closure on random moist columns; returns its inputs and outputs."""
    from aoba import constants as C
    from aoba.crm_self_distill import apply_exact_conservation_closure

    g = torch.Generator().manual_seed(seed)
    u = lambda *s: torch.rand(*s, generator=g, dtype=torch.float64)  # noqa: E731
    nz = 40
    dz = (60.0 * 1.075 ** torch.arange(nz, dtype=torch.float64)).clamp(max=900.0).unsqueeze(1).expand(nz, nc).clone()
    z = torch.cumsum(dz, 0) - 0.5 * dz
    t0 = 303.0 - 35.0 * u(nc) ** 2
    temp = torch.clamp(t0 - (5.5 + 3.0 * u(nc)) * 1.0e-3 * z, min=195.0)
    pres = 1.0e5 * torch.exp(-z / 7900.0)
    qs = 0.622 * 611.2 * torch.exp(17.67 * (temp - 273.15) / (temp - 29.65)) / pres
    qv = qs * (0.95 - 0.5 * u(nc) * (z / 12000.0).clamp(max=1.0)) * (0.9 + 0.12 * u(nz, nc))
    qc, qi = 2.0e-4 * (u(nz, nc) - 0.7).clamp(min=0.0) * (temp > 255.0), 5.0e-5 * (u(nz, nc) - 0.6).clamp(min=0.0) * (temp < 265.0)
    exner = (pres / C.P_REF) ** C.KAPPA_D
    f = dict(
        raw_prof=3.0 * torch.randn(nc, 8, nz, generator=g, dtype=torch.float64), raw_scal=torch.randn(nc, 3, generator=g, dtype=torch.float64),
        rho_d=pres / (287.05 * temp), dz_c=dz, exner=exner, temp_sfc=temp[0], thm_post_ls=temp / exner * (1.0 + C.RV_OVER_RD * qv),
        qn_post_ls=qv + qc + qi, qp_pre=q_p * u(nz, nc) ** 4, qc_pre=qc, qi_pre=qi, u_pre=0.0 * qv, v_pre=0.0 * qv,
    )
    f["raw_prof"][:, 1] += 3.0
    for k in ("shf", "evap", "tau_x", "tau_y"):
        f[k] = torch.zeros(nc, dtype=torch.float64)
    f = {k: v.to(dtype=dtype, device=dev) for k, v in f.items()}
    return f, apply_exact_conservation_closure(**f, dt=720.0, want_flux=want_flux)


def _conv_args(f: dict[str, torch.Tensor], out: dict[str, torch.Tensor], r18=0.985, rd=0.89, seed: int = 1) -> list:
    g = torch.Generator().manual_seed(seed)
    qn0 = out["water_flux"][0]
    noise = (0.03 * (torch.rand(qn0.shape, generator=g, dtype=torch.float64) - 0.5)).to(qn0)
    z0 = torch.zeros_like(qn0[0])
    return [
        qn0 * (r18 + noise), qn0 * (rd + 7.0 * noise), z0, z0, z0, z0, z0,
        out["q_n"], f["rho_d"], f["dz_c"], out["precip_rain"], out["precip_snow"], out["water_flux"], 720.0,
    ]


def test_closure_water_fluxes_rebuild_the_host_water() -> None:
    """The exported fluxes must give the host's own vapor and precipitation, otherwise isotopes follow other water."""
    f, out = _closure(512)
    q_tot, m, w, _, dqo, _, q_cond, q_out, p_fall, ev, _ = out["water_flux"].unbind(0)
    dm = f["rho_d"] * f["dz_c"]
    assert float(m.max()) > 10.0 and float((m * dqo).sum(0).max()) > 1.0e-3  # the plume is active [kg m^-2]
    q, qu = q_tot.clone(), torch.zeros_like(q_tot[0])
    for k in range(q.shape[0] - 1):
        mix = w[k] * qu + (1.0 - w[k]) * q_tot[k]
        qu = mix - dqo[k]
        q[k] -= m[k] * (mix - q_tot[k + 1]) / dm[k]
        q[k + 1] += m[k] * (qu - q_tot[k + 1]) / dm[k + 1]
    assert (q - q_cond - (out["q_v"] - ev))[q > 0.0].abs().max() < 1.0e-12
    precip = (p_fall - ev * dm).sum(0) / 720.0
    assert (precip - out["precip_rain"] - out["precip_snow"]).abs().max() < 1.0e-12
    assert (q_cond - q_out - out["q_c"] - out["q_i"]).abs().max() < 1.0e-12


def test_convective_step_closes_the_isotope_budget() -> None:
    """Vapor and cloud together lose exactly what precipitation carries to the ground."""
    f, out = _closure(512, seed=2, q_p=0.0)
    wf = out["water_flux"]
    dm = f["rho_d"] * f["dz_c"]
    # Nothing stays in suspended precipitation, the only water whose isotopes are not accounted for
    wf[8] = wf[7] * dm
    wf[8, 1:] += wf[1, :-1] * wf[4, :-1]
    fall = torch.flip(torch.cumsum(torch.flip(wf[8], [0]), 0), [0])
    assert (fall - torch.flip(torch.cumsum(torch.flip(wf[9] * dm, [0]), 0), [0]) > -1.0e-9).all()
    a = _conv_args(f, out)
    q18, qd, d18, dd, *_ = wi._step_convective_isotopes_core(*a)
    p = (wf[8] - wf[9] * dm).sum(0)
    wet = (out["precip_rain"] + out["precip_snow"]) > 1.0e-8
    assert int(wet.sum()) > 100
    assert float(((out["q_c"] + out["q_i"]) * dm).sum(0).max()) > 0.05
    for q0, q1, d in ((a[0], q18, d18), (a[1], qd, dd)):
        lost = ((q0 - q1) * dm).sum(0)
        assert (lost - p * (1.0 + 1.0e-3 * d))[wet].abs().max() < 1.0e-9  # [kg m^-2]


def test_convective_step_preserves_unit_ratio_without_fractionation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wi, "equilibrium_fractionation_factors", lambda t: (torch.ones_like(t),) * 4)
    for name in ("KAPPA_DROP_18O", "KAPPA_DROP_HDO"):
        monkeypatch.setattr(wi, name, 1.0)
    f, out = _closure(512, seed=3)
    a = _conv_args(f, out)
    a[0] = a[1] = out["water_flux"][0]
    q18, _, d18, *_ = wi._step_convective_isotopes_core(*a)
    assert (q18 - out["q_n"]).abs().max() < 1.0e-12 and d18.abs().max() < 1.0e-8


def test_phase_changes_inside_a_layer_do_not_enrich_it() -> None:
    """All vapor condenses and subliming snow refills it, step after step: the layer's water must keep its ratio."""
    nz, dm, t = 3, 300.0, 208.0
    one = torch.ones(nz, 1, dtype=torch.float64)
    z0 = torch.zeros(1, dtype=torch.float64)
    qn = 1.48e-5 * one
    iso = wi.init_water_isotope_state(qn)
    wf = torch.zeros(11, nz, 1, dtype=torch.float64)
    wf[0], wf[5], wf[10] = qn, t, t
    wf[6], wf[7], wf[8], wf[9] = qn, 9.0e-7, 9.0e-7 * dm, 9.0e-7
    for _ in range(200):
        wi.step_water_isotopes(
            iso, qn, t * one, 0.3 * one, dm / 0.3 * one, torch.ones(1, dtype=torch.long), t + z0, z0, z0, z0, 720.0,
            qn_old=qn, water_flux=wf,
        )
    assert (iso.q_n_18o / qn - 0.988).abs().max() < 1.0e-8 and (iso.q_n_hdo / qn - 0.914).abs().max() < 1.0e-8


def test_convective_ratios_stay_positive_and_moderate() -> None:
    f, out = _closure(4096, seed=4, q_p=0.0)
    a = _conv_args(f, out)
    q18, qd, d18, *_ = wi._step_convective_isotopes_core(*a)
    wet = out["q_n"] > 1.0e-9
    r18, rd = (q18 / out["q_n"])[wet], (qd / out["q_n"])[wet]
    # Nothing can be heavier than condensate formed from the heaviest vapor (snow may sublimate entirely in a dry layer)
    a18, ad, _, _ = wi.equilibrium_fractionation_factors(out["water_flux"][10])
    qn0 = out["water_flux"][0]
    assert 0.80 < float(r18.min()) and float(r18.max()) < float(a18.max() * (a[0] / qn0).max())
    assert 0.1 < float(rd.min()) and float(rd.max()) < float(ad.max() * (a[1] / qn0).max())


@pytest.mark.skipif(not (torch.cuda.is_available() or torch.backends.mps.is_available()), reason="needs a GPU")
def test_gpu_closure_fluxes_and_convective_kernel_match_pytorch(monkeypatch: pytest.MonkeyPatch) -> None:
    from aoba.kernels import can_use_crm_metal, dispatch_water_isotopes_conv_metal

    dev = "cuda" if torch.cuda.is_available() else "mps"
    if not can_use_crm_metal(torch.ones(40, 8, device=dev)):
        pytest.skip("GPU kernels unavailable")
    f, ref = _closure(1024, torch.float32, seed=5)
    fg, gpu = _closure(1024, torch.float32, dev, seed=5)
    _, off = _closure(1024, torch.float32, dev, seed=5, want_flux=False)
    for k, v in off.items():
        assert torch.equal(v, gpu[k]), k  # exporting fluxes changes nothing in the host
    for i, name in enumerate(wi.WATER_FLUX_PLANES):
        x, y = ref["water_flux"][i], gpu["water_flux"][i].cpu()
        assert (x - y).abs().max() < 2.0e-3 * max(float(x.abs().max()), 1.0e-9), name
    # Same fluxes into both versions of the isotope step
    a = _conv_args(f, ref)
    out_c = wi._step_convective_isotopes_core(*a)
    out_g = [x.cpu() for x in dispatch_water_isotopes_conv_metal(*[x.to(dev) if torch.is_tensor(x) else x for x in a])]
    wet = ref["q_n"] > 1.0e-7
    for i, tol in ((0, 0.02), (1, 0.05)):
        assert (1000.0 * (out_g[i] - out_c[i]) / ref["q_n"])[wet].abs().max() < tol
    for i, tol in ((2, 0.02), (3, 0.1), (5, 0.02), (6, 0.1)):
        assert (out_g[i] - out_c[i]).abs().max() < tol
