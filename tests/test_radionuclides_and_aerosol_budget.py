#!/usr/bin/env python3
"""222Rn / 210Pb tracers and the aerosol, dust and 210Pb budget accumulators."""

from __future__ import annotations

import math
import sys
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import torch

from aoba.aerosols import (
    BUDGET_FIELDS,
    PB210_LAMBDA_S,
    RN222_EMIS_LAND,
    RN222_EMIS_LOW,
    RN222_LAMBDA_S,
    init_natural_aerosol_state,
    init_radionuclide_tracers,
    read_budget_means,
    step_natural_aerosols_column,
)
from aoba.coupled_model import AOBAConfig, init_aoba_model, step_aoba_model
from aoba.dust import dust_two_mode_budget, step_dust_two_mode_column
from aoba.surface import SURF_ICESHEET, SURF_LAND, SURF_OCEAN

_DEVS = [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])


def _column(nz: int = 40, nc: int = 6, dev: torch.device = torch.device("cpu")):
    dz = torch.full((nz, nc), 300.0, device=dev)
    z_c = torch.cumsum(dz, dim=0) - 0.5 * dz
    rho = 1.2 * torch.exp(-z_c / 8500.0)
    return dz, z_c, rho


def _ix(name: str) -> int:
    return BUDGET_FIELDS.index(name)


def _run_aerosols(dev: torch.device, n_steps: int = 24, dt: float = 900.0, pflux_shape: torch.Tensor | None = None):
    """Six columns: ocean/land, with and without rain; returns state, start and end burdens, mean budget fluxes.

    `pflux_shape` `[nz]`, when given, is the layer precipitation flux per unit surface precipitation.
    """
    nz, nc = 40, 6
    dz, _, rho = _column(nz, nc, dev)
    st = torch.tensor([SURF_OCEAN, SURF_OCEAN, SURF_LAND, SURF_LAND, SURF_LAND, SURF_OCEAN], device=dev)
    pr = torch.tensor([0.0, 3.0e-4, 0.0, 2.0e-4, 1.0e-3, 5.0e-5], device=dev)  # [kg m-2 s-1]
    one = torch.ones(nc, device=dev)
    aero = init_natural_aerosol_state(nz, nc, dev)
    gen = torch.Generator().manual_seed(3)
    for name in ("q_ss", "q_so4", "q_bc", "q_oc"):
        setattr(aero, name, (1.0e-9 * torch.rand((nz, nc), generator=gen)).to(dev))
    m = rho * dz
    b0 = torch.stack([(m * getattr(aero, f"q_{s}")).sum(0) for s in ("ss", "so4", "bc", "oc")])
    for _ in range(n_steps):
        step_natural_aerosols_column(
            aero, rho, dz, st, 295.0 * one, 9.0 * one, torch.zeros(nc, device=dev), pr, dt=dt,
            fire_bc_kg_m2s=2.0e-11 * one, fire_oc_kg_m2s=1.0e-10 * one, u_star_cell=0.4 * one,
            anthro_so4_kg_m2s=3.0e-11 * one, rh_3d=torch.full((nz, nc), 0.7, device=dev),
            precip_flux_k=(pflux_shape.to(dev).unsqueeze(1) * pr if pflux_shape is not None else None),
        )
    b1 = torch.stack([(m * getattr(aero, f"q_{s}")).sum(0) for s in ("ss", "so4", "bc", "oc")])
    assert abs(float(aero.budget_acc_s) - n_steps * dt) < 1.0
    return aero, b0, b1, read_budget_means(aero), n_steps * dt, pr


def test_aerosol_budget_closes_and_splits_dry_and_wet() -> None:
    """Burden change equals emission minus dry and wet deposition; no rain means no wet removal."""
    out = {}
    for dev in _DEVS:
        aero, b0, b1, mean, t_tot, pr = _run_aerosols(dev)
        for i, sp in enumerate(("ss", "so4", "bc", "oc")):
            e, d, w = mean[f"emis_{sp}"], mean[f"drydep_{sp}"], mean[f"wetdep_{sp}"]
            resid = (b1[i] - b0[i]) - t_tot * (e - d - w)
            scale = b0[i] + t_tot * (e + d + w)
            assert float((resid.abs() / scale).max()) < 2.0e-3, (dev, sp, resid, scale)
            dry_cols = pr == 0.0
            assert float(w[dry_cols].max()) <= 1.0e-4 * float(d[dry_cols].max()), (dev, sp, w, d)  # float32 round-off
            assert float(w[4]) > float(w[3]) > 0.0, (dev, sp, w)  # Heavier rain washes out more
        assert torch.isfinite(aero.budget_acc).all() and float(aero.budget_acc_s) == 0.0  # Reset by the read
        out[dev.type] = mean
    if "cuda" in out:
        for k, v in out["cpu"].items():
            if k.endswith("_dust") or k.endswith("rn222") or k.endswith("pb210"):
                continue
            ref = float(v.abs().max())
            if ref > 0.0:
                assert float((v - out["cuda"][k].cpu()).abs().max()) < 2.0e-3 * ref, k


def test_dust_budget_closes() -> None:
    for dev in _DEVS:
        nz, nc = 40, 3
        dz, z_c, rho = _column(nz, nc, dev)
        m = rho * dz
        qf = torch.zeros((nz, nc), device=dev)
        qc = torch.zeros((nz, nc), device=dev)
        pr = torch.tensor([0.0, 2.0e-4, 1.0e-3], device=dev)
        emit = torch.full((nc,), 2.0e-9, device=dev)
        acc = torch.zeros((3, nc), device=dev)
        dt = 900.0
        for _ in range(48):
            qf1, qc1, _ = step_dust_two_mode_column(qf, qc, rho, dz, z_c, emit, pr, torch.full((nc,), 0.5, device=dev), dt)
            acc += dt * dust_two_mode_budget(qf, qc, qf1, qc1, rho, dz, emit, pr, dt)
            qf, qc = qf1, qc1
        burden = (m * (qf + qc)).sum(0)
        resid = burden - (acc[0] - acc[1] - acc[2])
        assert float((resid.abs() / acc[0]).max()) < 2.0e-3, (dev, resid, acc)
        assert float(acc[2, 0]) < 1.0e-4 * float(acc[1, 0])  # No rain, no wet deposition (float32 round-off)
        assert float(acc[2, 2]) > float(acc[2, 1]) > 0.0


def _rn_aero(dev: torch.device, lat_deg: list[float]):
    nz, nc = 40, len(lat_deg)
    aero = init_natural_aerosol_state(nz, nc, dev)
    init_radionuclide_tracers(aero, torch.deg2rad(torch.tensor(lat_deg, device=dev)))
    return aero


def test_radon_source_follows_jacob_1997() -> None:
    lat = [10.0, 10.0, 65.0, 75.0, 10.0, 10.0, -80.0]
    st = torch.tensor([SURF_LAND, SURF_LAND, SURF_LAND, SURF_LAND, SURF_OCEAN, SURF_OCEAN, SURF_ICESHEET])
    t_air = torch.tensor([290.0, 260.0, 280.0, 280.0, 290.0, 290.0, 240.0])
    f_ice = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0])
    aero = _rn_aero(torch.device("cpu"), lat)
    dz, _, rho = _column(40, len(lat))
    from aoba.aerosols import step_radionuclides_column

    emis, _, _ = step_radionuclides_column(
        aero, rho, dz, st, f_ice, t_air, torch.zeros(len(lat)), torch.full((len(lat),), 0.3), 600.0
    )
    want = [RN222_EMIS_LAND, RN222_EMIS_LAND / 3.0, RN222_EMIS_LOW, 0.0, RN222_EMIS_LOW, 0.5 * RN222_EMIS_LOW, 0.0]
    assert torch.allclose(emis, torch.tensor(want), rtol=1.0e-6), emis


def test_radon_and_lead_conserve_atoms() -> None:
    """Without advection, 222Rn + 210Pb atoms = emitted - deposited; 222Rn approaches E / lambda."""
    for dev in _DEVS:
        nc = 3
        aero = _rn_aero(dev, [20.0] * nc)
        dz, _, rho = _column(40, nc, dev)
        m = rho * dz
        st = torch.full((nc,), SURF_LAND, device=dev)
        one = torch.ones(nc, device=dev)
        pr = torch.tensor([0.0, 1.0e-5, 1.0e-4], device=dev)
        dt, n = 3600.0, 24 * 30
        for _ in range(n):
            step_natural_aerosols_column(
                aero, rho, dz, st, 295.0 * one, 5.0 * one, 0.0 * one, pr, dt=dt, u_star_cell=0.4 * one,
                temp_3d=torch.full((40, nc), 290.0, device=dev), enable_natural_sources=False,
            )
        acc = aero.budget_acc
        emitted, dep = acc[_ix("emis_rn222")], acc[_ix("drydep_pb210")] + acc[_ix("wetdep_pb210")]
        rn, pb = (m * aero.q_rn222).sum(0), (m * aero.q_pb210).sum(0)
        # 222Rn that decayed is 210Pb; 210Pb decay over a month is 6e-5 of it
        resid = (rn + pb) - (emitted - dep)
        assert float((resid.abs() / emitted).max()) < 2.0e-3, (dev, resid / emitted)
        e_rn = RN222_EMIS_LAND / RN222_LAMBDA_S * (1.0 - math.exp(-RN222_LAMBDA_S * n * dt))
        assert float(((rn - e_rn).abs() / e_rn).max()) < 5.0e-3, (dev, rn, e_rn)
        assert float(pb[2]) < float(pb[1]) < float(pb[0])  # Rain removes 210Pb
        assert PB210_LAMBDA_S < 1.0e-9


def test_coupled_radionuclides_are_advected_and_conserved() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = AOBAConfig(
        glevel=3, nz=18, z_top=48000.0, z_sponge_base=36000.0, dt_host=720.0, crm_nx=1, crm_ny=1,
        enable_natural_aerosols=True, enable_radionuclide_tracers=True,
    )
    model = init_aoba_model(cfg, device=dev)
    for _ in range(6):
        step_aoba_model(model)
    ae = model.aerosols
    assert ae is not None and ae.q_rn222 is not None and ae.q_pb210 is not None
    assert torch.isfinite(ae.q_rn222).all() and torch.isfinite(ae.q_pb210).all()
    area = model.mesh.area_cell
    m = model.atmos.rho_d * model.atmos.dz_c
    inv = float(((m * (ae.q_rn222 + ae.q_pb210)).sum(0) * area).sum())
    acc = ae.budget_acc
    emitted = float((acc[_ix("emis_rn222")] * area).sum())
    dep = float(((acc[_ix("drydep_pb210")] + acc[_ix("wetdep_pb210")]) * area).sum())
    assert emitted > 0.0
    assert abs(inv - (emitted - dep)) < 0.02 * emitted, (inv, emitted, dep)
    land = model.sfc.surf_type == SURF_LAND
    assert float(ae.q_rn222[0][land].mean()) > 20.0 * float(ae.q_rn222[0][~land].mean())
    assert float(ae.q_rn222[3:].max()) > 0.0  # Mixed and advected above the surface layers


def _plume_flux(nz: int, nc: int, dz: torch.Tensor, rho: torch.Tensor, dev: torch.device, scale: float = 1.0):
    """Synthetic closure fluxes: a plume from the surface to ~9 km raining out above 3 km, rain evaporating below 2 km."""
    from aoba.water_isotopes import WATER_FLUX_PLANES

    z_top = torch.cumsum(dz, dim=0)
    wf = torch.zeros((len(WATER_FLUX_PLANES), nz, nc), device=dev)
    prof = torch.clamp(1.0 - z_top / 9000.0, min=0.0) * torch.clamp(z_top / 600.0, max=1.0)
    col = torch.linspace(0.2, 1.0, nc, device=dev)  # columns from weak to strong convection
    wf[1] = scale * 4.0 * prof * col  # updraft air crossing each face per step [kg m^-2]
    wf[1, -1] = 0.0
    wf[2] = torch.where(z_top > 600.0, 0.9, 0.3).expand(nz, nc)
    wf[3] = torch.where(z_top > 2000.0, 1.0e-3, 0.0).expand(nz, nc)
    wf[4] = torch.where(z_top > 3000.0, 0.4e-3, 0.0).expand(nz, nc)
    p_layer = (wf[1] * wf[4]).roll(1, dims=0)  # plume rain released in the layer above each face
    p_layer[0] = 0.0
    wf[8] = p_layer + torch.where(z_top > 3000.0, 2.0e-3, 0.0)  # plus layer (stratiform) rain [kg m^-2 per step]
    wf[9] = torch.where(z_top < 2000.0, 1.0e-6, 0.0).expand(nz, nc)  # evaporation [kg kg^-1 per step]
    return wf


def test_aerosol_plume_transport_conserves_and_lifts():
    from aoba.aerosols import PLUME_R_SOLUBLE, _aerosol_plume_transport_core, aerosol_plume_transport

    nz, nc = 40, 6
    for dev in _DEVS:
        dz, z_c, rho = _column(nz, nc, dev)
        dm = rho * dz
        for scale in (1.0, 40.0):  # 40x needs several sub-steps
            wf = _plume_flux(nz, nc, dz, rho, dev, scale)
            q = torch.zeros((3, nz, nc), device=dev)
            q[:, :3] = 1.0e-9  # tracer in the lowest 900 m
            r = torch.stack([torch.zeros(nc, device=dev), torch.full((nc,), PLUME_R_SOLUBLE, device=dev),
                             torch.full((nc,), 0.4, device=dev)], dim=0)
            q_new, wet = aerosol_plume_transport(q, rho, dz, wf, r)
            m0, m1 = (q * dm).sum(dim=1), (q_new * dm).sum(dim=1)
            assert torch.all(q_new >= 0.0)
            # Column mass closes: before = after + wet deposition; the insoluble gas is not scavenged
            assert torch.allclose(m1 + wet, m0, rtol=2.0e-5, atol=1.0e-18)
            assert float(wet[0].abs().max()) == 0.0
            assert torch.all(wet[1] > wet[2]) and torch.all(wet[2] > 0.0)
            # The plume lifts the gas out of the boundary layer, more in stronger convection
            above = (q_new[0] * dm)[z_c.squeeze() > 3000.0 if z_c.dim() == 1 else (z_c[:, 0] > 3000.0)].sum(dim=0)
            assert torch.all(above > 0.0) and torch.all(above[1:] > above[:-1])
            if dev.type == "cuda":
                q_ref, wet_ref = _aerosol_plume_transport_core(q, rho, dz, wf, r)
                assert torch.allclose(q_new, q_ref, rtol=1.0e-4, atol=1.0e-16)
                assert torch.allclose(wet, wet_ref, rtol=1.0e-4, atol=1.0e-16)


def test_aerosol_plume_transport_releases_on_evaporation():
    from aoba.aerosols import _aerosol_plume_transport_core

    nz, nc = 40, 2
    dz, z_c, rho = _column(nz, nc)
    wf = _plume_flux(nz, nc, dz, rho, torch.device("cpu"))
    q = torch.zeros((1, nz, nc))
    q[:, :3] = 1.0e-9
    r = torch.ones((1, nc))
    _, wet_dry_air = _aerosol_plume_transport_core(q, rho, dz, torch.cat([wf[:9], torch.zeros_like(wf[9:10]), wf[10:]]), r)
    _, wet_evap = _aerosol_plume_transport_core(q, rho, dz, wf, r)
    assert torch.all(wet_evap < wet_dry_air)


def test_precip_flux_profile_follows_release_and_evaporation():
    from aoba.aerosols import precip_flux_profile

    nz, nc = 40, 3
    dz, z_c, rho = _column(nz, nc)
    wf = _plume_flux(nz, nc, dz, rho, torch.device("cpu"))
    wf[8] = torch.where(z_c < 6000.0, wf[8], 0.0)  # cloud tops at 6 km
    dt = 600.0
    f = precip_flux_profile(wf, rho, dz, dt)
    assert torch.all(f >= 0.0)
    top = int((wf[8].sum(dim=1) > 0.0).nonzero().max())
    assert float(f[top + 1:].abs().max()) == 0.0  # nothing above the highest precipitating layer
    # Flux out of the lowest layer = released minus evaporated (no layer runs dry here)
    sfc = (wf[8].sum(dim=0) - (wf[9] * rho * dz).sum(dim=0)) / dt
    p = torch.zeros(nc)
    for k in range(nz - 1, -1, -1):  # face fluxes back from the layer means
        p_bot = 2.0 * f[k] * dt - p
        p = p_bot
    f_bot = p / dt
    assert torch.allclose(f_bot, sfc, rtol=1.0e-4)
    # Evaporation in the lowest 2 km: the flux shrinks downward there
    k2 = int((z_c[:, 0] < 2000.0).nonzero().max())
    assert torch.all(f[0] < f[k2])
    # A layer that would evaporate more than reaches it runs dry instead of going negative
    wf2 = wf.clone()
    wf2[9] = 1.0
    assert float(precip_flux_profile(wf2, rho, dz, dt)[0].abs().max()) == 0.0


def test_aerosol_flux_washout_closes_and_matches_on_gpu() -> None:
    """With the layer-flux washout the budget closes, CPU and GPU agree, and layers without precipitation flux keep
    their aerosol even under surface rain."""
    nz = 40
    dz, z_c, _ = _column(nz, 1)
    shape = torch.where(z_c[:, 0] < 4000.0, 1.0, 0.0)
    out = {}
    for dev in _DEVS:
        aero, b0, b1, mean, t_tot, pr = _run_aerosols(dev, pflux_shape=shape)
        for i, sp in enumerate(("ss", "so4", "bc", "oc")):
            e, d, w = mean[f"emis_{sp}"], mean[f"drydep_{sp}"], mean[f"wetdep_{sp}"]
            resid = (b1[i] - b0[i]) - t_tot * (e - d - w)
            scale = b0[i] + t_tot * (e + d + w)
            assert float((resid.abs() / scale).max()) < 2.0e-3, (dev, sp, resid, scale)
            assert float(w[4]) > float(w[3]) > 0.0, (dev, sp, w)
        out[dev.type] = (mean, aero)
        # No flux anywhere: no wet removal although the surface precipitation is unchanged
        _, _, _, mean0, _, pr0 = _run_aerosols(dev, n_steps=4, pflux_shape=torch.zeros(nz))
        for sp in ("ss", "so4", "bc", "oc"):
            assert float(mean0[f"wetdep_{sp}"].abs().max()) <= 1.0e-4 * float(mean0[f"drydep_{sp}"].abs().max()), sp
    # Less washout aloft than the fixed 14 km profile: more sulfate stays above 4 km in the rainiest column
    aero_fixed = _run_aerosols(_DEVS[0])[0]
    hi = z_c[:, 0] > 4000.0
    assert float(out["cpu"][1].q_so4[hi, 4].sum()) > float(aero_fixed.q_so4[hi, 4].sum())
    if "cuda" in out:
        for k, v in out["cpu"][0].items():
            if k.endswith("_dust") or k.endswith("rn222") or k.endswith("pb210"):
                continue
            ref = float(v.abs().max())
            if ref > 0.0:
                assert float((v - out["cuda"][0][k].cpu()).abs().max()) < 2.0e-3 * ref, k


def test_aerosol_rainout_conserves_and_matches_on_gpu() -> None:
    """Column mass closes, CPU and GPU agree, dry columns keep their tracer, and evaporation returns part of it."""
    from aoba.aerosols import _aerosol_rainout_core, aerosol_rainout

    nz, nc, dt = 40, 6, 720.0
    for dev in _DEVS:
        dz, z_c, rho = _column(nz, nc, dev)
        dm = rho * dz
        wf = _plume_flux(nz, nc, dz, rho, dev)
        wf[7] = torch.where((z_c > 1500.0) & (z_c < 8000.0), 2.0e-6, 0.0)
        wf[8] = wf[7] * dm
        wf[8, :, 0] = wf[7, :, 0] = 0.0  # first column: no precipitation at all
        wf[10] = 295.0 - 6.5e-3 * z_c    # liquid, mixed-phase and ice layers
        q = 1.0e-9 * torch.ones((3, nz, nc), device=dev)
        r = torch.stack([torch.full((3, nc), x, device=dev) for x in (0.85, 0.75, 0.10)], dim=0)
        r[:, 2] = 0.0  # third tracer: below-cloud only
        c = torch.tensor([[1.0e-3, 1.0e-1, 1.0e-3], [5.0e-3, 5.0e-3, 5.0e-3]], device=dev)
        q_new, wet = aerosol_rainout(q, rho, dz, wf, r, c, dt)
        assert torch.all(q_new >= 0.0)
        assert torch.allclose((q_new * dm).sum(1) + wet, (q * dm).sum(1), rtol=2.0e-5)
        assert float(wet[:, 0].abs().max()) == 0.0 and torch.allclose(q_new[:, :, 0], q[:, :, 0], rtol=1.0e-6)
        assert torch.all(wet[1, 1:] > wet[0, 1:]) and torch.all(wet[0, 1:] > wet[2, 1:]) and torch.all(wet[2, 1:] > 0.0)
        no_evap = wf.clone()
        no_evap[9] = 0.0
        assert torch.all(aerosol_rainout(q, rho, dz, no_evap, r, c, dt)[1][:, 1:] > wet[:, 1:])
        q_ref, wet_ref = _aerosol_rainout_core(q, rho, dz, wf, r, c, dt)
        assert torch.allclose(q_new, q_ref, rtol=1.0e-5) and torch.allclose(wet, wet_ref, rtol=1.0e-4, atol=1.0e-16)


def test_aerosol_rainout_in_cloud_rate() -> None:
    """One precipitating layer loses R f (1 - exp(-k dt)), k = k_min + Q / L, f = Q / (k L)."""
    from aoba.aerosols import RAINOUT_K_MIN_S, RAINOUT_L_CLOUD, _aerosol_rainout_core

    nz, nc, dt = 40, 1, 720.0
    dz, _, rho = _column(nz, nc)
    wf = torch.zeros((11, nz, nc))
    wf[7, 5], wf[10] = 1.0e-5, 290.0
    wf[8] = wf[7] * rho * dz
    q = torch.ones((1, nz, nc))
    q_new, _ = _aerosol_rainout_core(q, rho, dz, wf, torch.full((3, 1, nc), 0.85), torch.zeros((2, 1)), dt)
    rate = 1.0e-5 * float(rho[5, 0]) / dt
    k = RAINOUT_K_MIN_S + rate / RAINOUT_L_CLOUD
    want = 1.0 - 0.85 * rate / (k * RAINOUT_L_CLOUD) * (1.0 - math.exp(-k * dt))
    assert abs(float(q_new[0, 5, 0]) - want) < 1.0e-6
    assert float((q_new[0, :5] - 1.0).abs().max()) == 0.0  # no below-cloud coefficient, no loss below


def test_aerosol_rainout_budget_closes_in_column_step() -> None:
    """With the rainout option, burdens change by emission minus dry and wet deposition, 210Pb included."""
    nz, nc, dt, n = 40, 4, 720.0, 30
    out = {}
    for dev in _DEVS:
        dz, z_c, rho = _column(nz, nc, dev)
        m, one = rho * dz, torch.ones(nc, device=dev)
        wf = _plume_flux(nz, nc, dz, rho, dev)
        wf[7] = torch.where((z_c > 900.0) & (z_c < 6000.0), 2.0e-6, 0.0)
        wf[7, :, 0] = 0.0
        wf[8] = wf[7] * m
        wf[9, :, 1:] *= 0.2
        wf[10] = 295.0 - 6.5e-3 * z_c
        aero = _rn_aero(dev, [20.0] * nc)
        for name in ("q_ss", "q_so4", "q_bc", "q_oc"):
            setattr(aero, name, torch.full((nz, nc), 1.0e-9, device=dev))
        b0 = torch.stack([(m * getattr(aero, f"q_{s}")).sum(0) for s in ("ss", "so4", "bc", "oc")])
        for _ in range(n):
            step_natural_aerosols_column(
                aero, rho, dz, torch.full((nc,), SURF_LAND, device=dev), 295.0 * one, 5.0 * one, 0.0 * one, 1.0e-3 * one, dt=dt,
                u_star_cell=0.4 * one, anthro_so4_kg_m2s=3.0e-11 * one, anthro_bc_kg_m2s=3.0e-12 * one,
                temp_3d=torch.full((nz, nc), 290.0, device=dev), rainout_flux=wf,
            )
        acc = aero.budget_acc
        for i, sp in enumerate(("ss", "so4", "bc", "oc")):
            e, d, w = (acc[_ix(f"{k}_{sp}")] for k in ("emis", "drydep", "wetdep"))
            b1 = (m * getattr(aero, f"q_{sp}")).sum(0)
            assert float((((b1 - b0[i]) - (e - d - w)).abs() / (b0[i] + e)).max()) < 2.0e-3, (dev, sp)
            # The surface rain rate itself removes nothing: only the closure's layer precipitation does
            assert float(w[0]) < 1.0e-3 * float(w[1]) and float(w[1]) > 0.0, (dev, sp, w)
        inv = (m * (aero.q_rn222 + aero.q_pb210)).sum(0)
        dep = acc[_ix("drydep_pb210")] + acc[_ix("wetdep_pb210")]
        assert float(((inv + dep - acc[_ix("emis_rn222")]).abs() / acc[_ix("emis_rn222")]).max()) < 2.0e-3
        assert float(acc[_ix("wetdep_pb210")][1]) > 0.0
        out[dev.type] = acc.cpu()
    if "cuda" in out:
        ref = out["cpu"].abs().amax(dim=1).clamp(min=1.0e-30)
        assert float(((out["cuda"] - out["cpu"]).abs().amax(dim=1) / ref)[: _ix("emis_dust")].max()) < 2.0e-3
