"""Prognostic Stable Water Isotopes (H2^18O and HDO) for Paleoclimate Ice-Core Comparison.

Tracks VSMOW-normalized heavy-water vapor mixing ratios `q_v_18o` and `q_v_hdo` `[Nz, N_cells]`
advected conservatively by AOBA's fused SCVT FCT solver alongside atmospheric moisture `q_n`:
    R_i = q_v_i / q_v,   delta_i [permil] = (R_i - 1) * 1000   (relative to VSMOW = 1.0)

Physical Parameterizations & References
---------------------------------------
1. **Liquid-Vapor Equilibrium Fractionation** (Majoube, 1971, *J. Chim. Phys.*, 68, 1423-1436):
   - ln(alpha_l^18) = 1137/T^2 - 0.4156/T - 0.0020667
   - ln(alpha_l^D)  = 24844/T^2 - 76.248/T + 0.052612
2. **Ice-Vapor Equilibrium & Supersaturation Kinetic Fractionation**
   (Majoube, 1971; Merlivat & Nief, 1967, *Tellus*, 19, 122; Jouzel & Merlivat, 1984, *JGR*, 89):
   - ln(alpha_i^18) = 11.839/T - 0.028224
   - ln(alpha_i^D)  = 16288/T^2 - 0.0934
   - Kinetic supersaturation damping `S_i = 1.0 - 0.0042 * (T - 273.15)` below freezing reproduces
     Antarctic/Greenland d-excess (`d = dD - 8 * d18O`).
3. **Craig & Gordon (1965) / Merlivat & Jouzel (1979) Marine Evaporation Fractionation**:
   - Ocean surface isotopic ratio `R_ocn = 1.0` (0 permil VSMOW) with kinetic diffusivity
     factors (`k_18 = 0.006`, `k_D = 0.0053`), producing realistic marine vapor `~ -11 permil`.
   - The humidity `h` is relative to saturation at the sea-surface temperature (`ocean_surface_humidity`).
4. **Conservative Flux-Form Column Transport, Condensation & Snow/Ice-Core Archiving**:
   - The host MYNN `K_h` adds the two-way turbulent exchange of isotopes between layers (`turbulent_exchange_mass`).
   - Every water flux (evaporation, net inter-layer vapor flux, net condensation, precipitation, raindrop
     exchange) carries isotopes, solved implicitly as a diagonally dominant tridiagonal system without
     ratio clamps, so `dI = R_evap E - R_precip P - R_cond S` closes to round-off (`S` = condensate storage).
   - Archives snowfall `d18o_snow_permil` & `dd_snow_permil` for direct proxy comparison with ice cores.

AOBA Formulation Reference: Sec. 10.7, Eqs. (10.9)-(10.13) (Prognostic 3D H2^18O/HDO, Craig-Gordon & flux-form condensation).
"""

from __future__ import annotations

from dataclasses import dataclass
import torch

from aoba import constants as C
from aoba.runtime import maybe_cuda_compile
from aoba.surface import SURF_OCEAN
from aoba.thermodynamics import esat_liquid

# Kinetic evaporation factors over open ocean (Merlivat & Jouzel, 1979, JGR, 84, 5029)
K_KIN_18O_SMOOTH: float = 0.0060   # Smooth regime (U_10 < 7 m s^-1)
K_KIN_18O: float = 0.0060          # Backward-compatible alias
K_KIN_HDO: float = 0.00528         # 0.88 * K_KIN_18O_SMOOTH (Merlivat, 1978)
U10_ROUGH_SWITCH_MS: float = 7.0   # Aerodynamic smooth-to-rough ocean transition [m s^-1]
K_KIN_18O_SOIL: float = 0.0120     # Bare-soil diffusive boundary-layer kinetic factor (Mathieu & Bariac, 1996)
K_KIN_D_OVER_18: float = 0.88      # Merlivat (1978) ratio k_D / k_18
# Ratio diffusivity ratios D_light / D_heavy for snow kinetic supersaturation (Jouzel & Merlivat, 1984)
DIFF_RATIO_18O: float = 1.0285
DIFF_RATIO_HDO: float = 1.0251
# Below-cloud raindrop diffusive kinetic ratios (D_light / D_heavy)^0.58 (Stewart, 1975, JGR, 80, 1133)
KAPPA_DROP_18O: float = 1.0285 ** 0.58   # = 1.01645
KAPPA_DROP_HDO: float = 1.0251 ** 0.58   # = 1.01449
Z_COND_TOP_M: float = 14000.0      # Top of the net-condensation layer [m above ground]
Z_SUBCLOUD_M: float = 1500.0       # Depth of the vapor reservoir exchanging isotopes with falling rain [m]
RAIN_REEVAP_PREF_KGM2S: float = 1.5e-4   # Reference rain intensity (~13 mm/day) for sub-cloud re-evaporation (Risi et al., 2008)


@dataclass
class WaterIsotopeState:
    """Prognostic 3D atmospheric H2^18O / HDO vapor fields & precipitation/ice-core archives."""

    q_v_18o: torch.Tensor              # [Nz, N_cells] VSMOW-normalized H2^18O vapor [kg kg^-1]
    q_v_hdo: torch.Tensor              # [Nz, N_cells] VSMOW-normalized HDO vapor [kg kg^-1]
    d18o_precip_permil: torch.Tensor   # [N_cells] instantaneous precipitation d18O [permil VSMOW]
    dd_precip_permil: torch.Tensor     # [N_cells] instantaneous precipitation dD [permil VSMOW]
    dexcess_permil: torch.Tensor       # [N_cells] precipitation deuterium excess d = dD - 8*d18O [permil]
    d18o_snow_permil: torch.Tensor     # [N_cells] accumulated snowpack/ice-core d18O archive [permil]
    dd_snow_permil: torch.Tensor       # [N_cells] accumulated snowpack/ice-core dD archive [permil]
    snow_iso_weight: torch.Tensor      # [N_cells] cumulative snowfall mass weight [kg m^-2]


def ocean_surface_humidity(
    q_v_0: torch.Tensor,       # [N_cells] lowest-layer vapor [kg kg^-1]
    t_ocean: torch.Tensor,     # [N_cells] open-water surface temperature [K]
    pres_0: torch.Tensor,      # [N_cells] lowest-layer mid-point pressure [Pa]
    rho_d_0: torch.Tensor,     # [N_cells] lowest-layer dry density [kg m^-3]
    dz_0: torch.Tensor,        # [N_cells] lowest-layer thickness [m]
) -> torch.Tensor:
    """Return the Craig-Gordon humidity `h = q_v / q_sat(SST)`, with the same seawater `q_sat` as the bulk evaporation.

    `h` must be the ratio that drives `E ~ q_sat(SST) (1 - h)`. The relative humidity of the air itself is much
    higher in cold-air outbreaks over warm water and would make the evaporated vapor too heavy with too low d-excess.
    """
    pres_sfc = pres_0 + 0.5 * C.GRAVITY * rho_d_0 * (1.0 + q_v_0) * dz_0
    e_s = esat_liquid(t_ocean)
    q_s = 0.98 * C.EPS_WATER * e_s / torch.clamp(pres_sfc - e_s, min=0.1 * pres_sfc)
    return torch.clamp(q_v_0, min=0.0) / q_s


def turbulent_exchange_mass(
    k_h_int: torch.Tensor,     # [Nz-1, N_cells] MYNN eddy diffusivity at interior faces [m^2 s^-1]
    q_v_mix: torch.Tensor,     # [Nz, N_cells] vapor right after the MYNN mixing [kg kg^-1]
    rho_d: torch.Tensor,       # [Nz, N_cells] dry density used by MYNN [kg m^-3]
    z_c: torch.Tensor,         # [Nz, N_cells] layer mid-point height [m]
    dt: float,
) -> torch.Tensor:
    """Return the vapor mass swapped both ways across each interior face by turbulence `[Nz-1, N_cells]` [kg m^-2].

    MYNN mixes vapor with the flux `c (q_k - q_{k+1})`, `c = dt rho K_h / dz`. The matching isotope flux
    `c (q_k R_k - q_{k+1} R_{k+1})` equals that net flux carrying the upwind ratio plus the two-way exchange
    `c min(q_k, q_{k+1}) (R_k - R_{k+1})`. The net part is already in the column water budget; this is the rest.
    """
    c = float(dt) * 0.5 * (rho_d[1:] + rho_d[:-1]) * k_h_int / torch.clamp(z_c[1:] - z_c[:-1], min=1.0)
    return c * torch.clamp(torch.minimum(q_v_mix[1:], q_v_mix[:-1]), min=0.0)


# AOBA Formulation Eqs. (10.9)-(10.10)
def equilibrium_fractionation_factors(
    temp_k: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(alpha_18_eff, alpha_d_eff, alpha_liq_18, alpha_liq_d)` at temperature `temp_k` [K].

    Blends liquid (Majoube, 1971) and ice (Merlivat & Nief, 1967 + Jouzel & Merlivat, 1984 kinetic)
    across the mixed-phase window `[253.15, 273.15] K`.
    """
    t = torch.clamp(temp_k, min=190.0, max=330.0)
    inv_t = 1.0 / t
    inv_t2 = inv_t * inv_t

    a_l18 = torch.exp(1137.0 * inv_t2 - 0.4156 * inv_t - 0.0020667)
    a_ld = torch.exp(24844.0 * inv_t2 - 76.248 * inv_t + 0.052612)

    a_i18_eq = torch.exp(11.839 * inv_t - 0.028224)
    a_id_eq = torch.exp(16288.0 * inv_t2 - 0.0934)

    # Jouzel & Merlivat (1984) supersaturation kinetic factor for ice crystal deposition
    s_ice = 1.0 + 0.0042 * torch.clamp(C.T_FREEZE - t, min=0.0, max=60.0)
    a_i18 = a_i18_eq * (s_ice / (1.0 + a_i18_eq * (s_ice - 1.0) * DIFF_RATIO_18O))
    a_id = a_id_eq * (s_ice / (1.0 + a_id_eq * (s_ice - 1.0) * DIFF_RATIO_HDO))

    f_liq = torch.clamp((t - C.T_ICE_ALL) / (C.T_FREEZE - C.T_ICE_ALL), 0.0, 1.0)
    a_18_eff = f_liq * a_l18 + (1.0 - f_liq) * a_i18
    a_d_eff = f_liq * a_ld + (1.0 - f_liq) * a_id
    return a_18_eff, a_d_eff, a_l18, a_ld


def init_water_isotope_state(q_v: torch.Tensor) -> WaterIsotopeState:
    """Initialize 3D H2^18O / HDO vapor near marine equilibrium (`-12 permil` d18O, `-86 permil` dD)."""
    qv_pos = torch.clamp(q_v, min=0.0)
    nc = q_v.shape[1]
    dev = q_v.device
    dtype = q_v.dtype
    z = torch.zeros((nc,), device=dev, dtype=dtype)
    return WaterIsotopeState(
        q_v_18o=qv_pos * 0.988,   # -12 permil VSMOW
        q_v_hdo=qv_pos * 0.914,   # -86 permil VSMOW (d-excess = +10 permil)
        d18o_precip_permil=torch.full((nc,), -5.0, device=dev, dtype=dtype),
        dd_precip_permil=torch.full((nc,), -30.0, device=dev, dtype=dtype),
        dexcess_permil=torch.full((nc,), 10.0, device=dev, dtype=dtype),
        d18o_snow_permil=torch.full((nc,), -20.0, device=dev, dtype=dtype),
        dd_snow_permil=torch.full((nc,), -150.0, device=dev, dtype=dtype),
        snow_iso_weight=z.clone(),
    )


def _step_water_isotopes_core(
    q_v_18o: torch.Tensor,
    q_v_hdo: torch.Tensor,
    d18o_precip: torch.Tensor,
    dd_precip: torch.Tensor,
    d18o_snow: torch.Tensor,
    dd_snow: torch.Tensor,
    snow_iso_weight: torch.Tensor,
    q_v: torch.Tensor,
    temp_c: torch.Tensor,
    rho_d: torch.Tensor,
    dz_c: torch.Tensor,
    surf_type: torch.Tensor,
    t_sfc: torch.Tensor,
    evap_cell: torch.Tensor,
    rain_cell: torch.Tensor,
    snow_cell: torch.Tensor,
    dt: float,
    rh_sfc: torch.Tensor | None,
    u10_cell: torch.Tensor | None,
    lai_cell: torch.Tensor | None,
    qv_old: torch.Tensor | None = None,
    h_ocn: torch.Tensor | None = None,
    mix_m: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
]:
    """Pure-tensor, flux-form water isotope update (PyTorch twin of the `water_isotopes_col` GPU kernel).

    The column vapor change `qv_old -> q_v` is decomposed into surface evaporation, net inter-layer vapor
    fluxes and net condensation, and each of those water fluxes carries isotopes. The column vapor isotope
    inventory `I` therefore satisfies, to round-off and for both isotopologues,
        I_new - I_old = R_evap * E - R_precip * P - R_cond * S,   S = E - P - (V_new - V_old)
    where `S` is the column storage change of (isotopically untracked) cloud condensate.
    """
    dtype = q_v.dtype
    nz = int(q_v.shape[0])
    dm = torch.clamp(rho_d * dz_c, min=1.0e-12)
    z_mid = torch.cumsum(dz_c, dim=0) - 0.5 * dz_c
    z0 = torch.zeros_like(t_sfc)

    a18_eff, ad_eff, a18_l, ad_l = equilibrium_fractionation_factors(temp_c)
    _, _, a18_sfc, ad_sfc = equilibrium_fractionation_factors(t_sfc)

    # 1. Water budget of the column [kg m^-2 per step]
    m_new = torch.clamp(q_v, min=0.0) * dm
    evap_m = evap_cell * float(dt)
    e_pos = torch.clamp(evap_m, min=0.0)
    dew = torch.clamp(-evap_m, min=0.0)
    rain_m = torch.clamp(rain_cell, min=0.0) * float(dt)
    snow_m = torch.clamp(snow_cell, min=0.0) * float(dt)
    precip_m = rain_m + snow_m

    # Vertical distribution of net condensation (tropospheric, mid-level weighted; sums to 1)
    is_trop_f = (z_mid < Z_COND_TOP_M).to(dtype)
    w_raw = m_new * is_trop_f * torch.clamp(z_mid / 1500.0, 0.2, 1.0) * torch.exp(-z_mid / 6000.0)
    w_raw = torch.cat([w_raw[:1] + 1.0e-12, w_raw[1:]], dim=0)
    w_cond = w_raw / w_raw.sum(dim=0)

    if qv_old is not None:
        m_old = torch.clamp(qv_old, min=0.0) * dm
        i18_old = q_v_18o * dm
        id_old = q_v_hdo * dm
        c_tot = evap_m - (m_new - m_old).sum(dim=0)
        c_k = c_tot.unsqueeze(0) * w_cond
        # Net upward vapor mass through the lower face of each layer, accumulated downward from F_top = 0
        f_lo = torch.flip(torch.cumsum(torch.flip((m_new - m_old) + c_k, dims=[0]), dim=0), dims=[0])
    else:
        # No pre-physics vapor: condensate storage is taken as zero and vapor is replenished in place
        c_tot = precip_m
        c_k = c_tot.unsqueeze(0) * w_cond
        m_old = m_new + c_k
        m_old = torch.cat([torch.clamp(m_old[:1] - evap_m.unsqueeze(0), min=0.0), m_old[1:]], dim=0)
        q_safe = torch.clamp(q_v, min=1.0e-12)
        i18_old = (q_v_18o / q_safe) * m_old
        id_old = (q_v_hdo / q_safe) * m_old
        f_lo = torch.zeros_like(m_new)

    # Interior faces only: in_up = inflow from the layer below, in_dn = inflow from the layer above
    in_up = torch.cat([torch.zeros_like(f_lo[:1]), torch.clamp(f_lo[1:], min=0.0)], dim=0)
    in_dn = torch.cat([torch.clamp(-f_lo[1:], min=0.0), torch.zeros_like(f_lo[:1])], dim=0)
    if mix_m is not None:  # turbulent two-way exchange: equal and opposite water fluxes
        in_up = torch.cat([in_up[:1], in_up[1:] + mix_m], dim=0)
        in_dn = torch.cat([in_dn[:-1] + mix_m, in_dn[-1:]], dim=0)
    c_pos = torch.clamp(c_k, min=0.0)
    c_neg = torch.clamp(-c_k, min=0.0)

    # 2. Surface evaporation ratio, linear in lowest-layer vapor: R_evap = A - B * R_0
    #    (Craig & Gordon, 1965; Merlivat & Jouzel, 1979)
    is_ocn = (surf_type == SURF_OCEAN).to(dtype)
    h_rel = torch.clamp(rh_sfc, 0.25, 0.94) if rh_sfc is not None else torch.full_like(t_sfc, 0.78)
    one_m_h = torch.clamp(1.0 - h_rel, min=0.06)
    h_o = torch.clamp(h_ocn, 0.05, 0.94) if h_ocn is not None else h_rel
    if u10_cell is not None:
        u10_pos = torch.clamp(u10_cell, min=0.0, max=50.0)
        k18_rough = torch.clamp(0.000285 * u10_pos + 0.00082, min=0.0028, max=0.012)
        k18_ocn = torch.where(u10_pos < U10_ROUGH_SWITCH_MS, torch.full_like(u10_pos, K_KIN_18O_SMOOTH), k18_rough)
    else:
        k18_ocn = torch.full_like(t_sfc, K_KIN_18O_SMOOTH)
    f_bare = torch.exp(-0.5 * torch.clamp(lai_cell, min=0.0)) if lai_cell is not None else z0

    # 3. Below-cloud raindrop factors (Stewart, 1975; Risi et al., 2008)
    h_sub = torch.clamp(rh_sfc, 0.25, 0.98) if rh_sfc is not None else torch.full_like(t_sfc, 0.78)
    one_m_hs = torch.clamp(1.0 - h_sub, min=0.02)
    rain_rate = torch.clamp(rain_cell, min=0.0)
    f_rain_share = torch.where(precip_m > 1.0e-12, rain_m / torch.clamp(precip_m, min=1.0e-12), z0)
    f_reevap = f_rain_share * torch.clamp(
        0.35 * one_m_hs / (1.0 + rain_rate / RAIN_REEVAP_PREF_KGM2S), min=0.0, max=0.45
    )
    ln_fdrop = torch.log(1.0 - f_reevap)
    f_eq = f_rain_share * torch.clamp(rain_rate / (rain_rate + RAIN_REEVAP_PREF_KGM2S), min=0.0, max=0.85) * h_sub
    is_sub = torch.cat([torch.ones_like(z_mid[:1]), (z_mid[1:] < Z_SUBCLOUD_M).to(dtype)], dim=0)
    m_sub = torch.clamp((m_new * is_sub).sum(dim=0), min=1.0e-9)

    def _solve(
        i_old: torch.Tensor, a_eff: torch.Tensor, a_l0: torch.Tensor, a_sfc: torch.Tensor,
        k_ocn: torch.Tensor, k_soil: float, kappa: float, d_precip: torch.Tensor, r_lo: float, r_hi: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r_soil = torch.clamp(1.0 + 0.85 * d_precip * 1.0e-3, r_lo, r_hi)
        cg_ocn = (1.0 - k_ocn) / torch.clamp(1.0 - h_o, min=0.06)
        cg_soil = f_bare * (1.0 - k_soil) / one_m_h
        ev_a = is_ocn * cg_ocn / a_sfc + (1.0 - is_ocn) * ((1.0 - f_bare) * r_soil + cg_soil * r_soil / a_sfc)
        ev_b = is_ocn * cg_ocn * h_o + (1.0 - is_ocn) * cg_soil * h_rel

        # Implicit upwind transport + condensation for the anomaly X = R - 1 (diagonally dominant M-matrix:
        # unconditionally positive, and R = 1 is preserved exactly when every fractionation factor is 1)
        r_old = (i_old + 1.0e-15 * dm) / (m_old + 1.0e-15 * dm)
        r_src = (w_cond * a_eff * r_old).sum(dim=0)
        diag = m_old + in_up + in_dn + c_neg + (a_eff - 1.0) * c_pos + 1.0e-15 * dm
        rhs = (i_old - m_old) + c_neg * (r_src - 1.0) - (a_eff - 1.0) * c_pos
        diag0 = diag[0] + e_pos * (1.0 + ev_b) + (a_sfc - 1.0) * dew
        rhs0 = rhs[0] + e_pos * (ev_a - ev_b - 1.0) - (a_sfc - 1.0) * dew
        cp: list[torch.Tensor] = []
        dp: list[torch.Tensor] = []
        c_prev, d_prev = z0, z0
        for k in range(nz):
            den = (diag0 if k == 0 else diag[k]) - in_up[k] * c_prev
            c_new = in_dn[k] / den
            d_prev = ((rhs0 if k == 0 else rhs[k]) + in_up[k] * d_prev) / den
            c_prev = c_new
            cp.append(c_prev)
            dp.append(d_prev)
        xs: list[torch.Tensor] = [dp[nz - 1]] * nz
        for k in range(nz - 2, -1, -1):
            xs[k] = dp[k] + cp[k] * xs[k + 1]
        r_new = 1.0 + torch.stack(xs, dim=0)

        # Ratio of the net condensate actually exchanged with vapor (c_tot * r_cond closes the budget)
        r_cond = torch.where(c_tot > 0.0, (w_cond * a_eff * r_new).sum(dim=0), r_src)

        # Raindrop <-> sub-cloud vapor exchange: R_drop = a * R_v_new + b * R_cond, solved implicitly so that
        # the isotopes gained by rain are exactly those lost by sub-cloud vapor
        ak = a_l0 * kappa
        den_s = torch.clamp(1.0 - ak * one_m_hs, min=0.10)
        gam = (a_l0 * h_sub) / den_s
        pw = torch.exp(torch.clamp(den_s / (ak * one_m_hs) * ln_fdrop, min=-10.0, max=0.0))
        ex_a = (1.0 - f_eq) * gam * (1.0 - pw) + f_eq * a_l0
        ex_b = (1.0 - f_eq) * pw
        r_sub = (m_new * is_sub * r_new).sum(dim=0) / m_sub
        d_r = rain_m * ((1.0 - ex_b) * r_cond - ex_a * r_sub) / (m_sub + rain_m * ex_a)
        # Uniform gain, or loss in proportion to each layer's ratio (same mass; a depleted layer cannot turn negative)
        d_rel = d_r / torch.where(d_r < 0.0, r_sub, torch.ones_like(r_sub))
        r_new = r_new + d_rel.unsqueeze(0) * is_sub * torch.where(d_r < 0.0, r_new, torch.ones_like(r_new))
        r_drop = ex_a * (r_sub + d_r) + ex_b * r_cond
        return r_new, r_cond, f_rain_share * r_drop + (1.0 - f_rain_share) * r_cond

    r18, r18_cond, r18_sfc_p = _solve(
        i18_old, a18_eff, a18_l[0], a18_sfc, k18_ocn, K_KIN_18O_SOIL, KAPPA_DROP_18O, d18o_precip, 0.965, 1.01
    )
    rd, rd_cond, rd_sfc_p = _solve(
        id_old, ad_eff, ad_l[0], ad_sfc, K_KIN_D_OVER_18 * k18_ocn, K_KIN_D_OVER_18 * K_KIN_18O_SOIL,
        KAPPA_DROP_HDO, dd_precip, 0.72, 1.05,
    )

    has_p = (rain_rate + torch.clamp(snow_cell, min=0.0)) > 1.0e-8
    d18o_precip_new = torch.where(has_p, (r18_sfc_p - 1.0) * 1000.0, d18o_precip)
    dd_precip_new = torch.where(has_p, (rd_sfc_p - 1.0) * 1000.0, dd_precip)
    dexcess_new = dd_precip_new - 8.0 * d18o_precip_new

    d18_sn_now = (r18_cond - 1.0) * 1000.0
    dd_sn_now = (rd_cond - 1.0) * 1000.0
    w_old = torch.clamp(snow_iso_weight, min=0.0, max=1000.0)
    w_new = w_old + snow_m
    alpha_sn = torch.where(w_new > 1.0e-9, snow_m / torch.clamp(w_new, min=1.0e-9), z0)
    d18o_snow_new = d18o_snow + (d18_sn_now - d18o_snow) * alpha_sn
    dd_snow_new = dd_snow + (dd_sn_now - dd_snow) * alpha_sn
    snow_w_new = torch.clamp(w_new, max=1000.0)

    q_pos = torch.clamp(q_v, min=0.0)
    return (
        r18 * q_pos,
        rd * q_pos,
        d18o_precip_new,
        dd_precip_new,
        dexcess_new,
        d18o_snow_new,
        dd_snow_new,
        snow_w_new,
    )


# AOBA Formulation Eqs. (10.10)-(10.13)
def step_water_isotopes(
    iso: WaterIsotopeState,
    q_v: torch.Tensor,            # [Nz, N_cells] updated atmospheric vapor [kg kg^-1]
    temp_c: torch.Tensor,         # [Nz, N_cells] temperature [K]
    rho_d: torch.Tensor,          # [Nz, N_cells] dry air density [kg m^-3]
    dz_c: torch.Tensor,           # [Nz, N_cells] layer thickness [m]
    surf_type: torch.Tensor,      # [N_cells] surface type (SURF_OCEAN = 0)
    t_sfc: torch.Tensor,          # [N_cells] surface temperature [K]
    evap_cell: torch.Tensor,      # [N_cells] surface evaporation [kg m^-2 s^-1]
    rain_cell: torch.Tensor,      # [N_cells] surface rain rate [kg m^-2 s^-1]
    snow_cell: torch.Tensor,      # [N_cells] surface snow rate [kg m^-2 s^-1]
    dt: float,
    *,
    rh_sfc: torch.Tensor | None = None,
    u10_cell: torch.Tensor | None = None,
    lai_cell: torch.Tensor | None = None,
    qv_old: torch.Tensor | None = None,
    h_ocn: torch.Tensor | None = None,
    mix_m: torch.Tensor | None = None,
) -> None:
    """Advance isotopic fractionation (Craig-Gordon wind-regime + bare-soil + condensation + Stewart raindrop exchange).

    Conservative and fully implicit: positive without ratio clamps. Pass `qv_old` (vapor at the time level of the
    incoming isotope fields) so the column budget closes; uses the fused Metal/CUDA column kernel when available.
    `h_ocn` is the SST-based humidity of `ocean_surface_humidity` for ocean evaporation; without it `rh_sfc` is used.
    `mix_m` is the two-way turbulent exchange of `turbulent_exchange_mass`; without it only net vapor fluxes carry isotopes.
    """
    from aoba.kernels import can_use_crm_metal, dispatch_water_isotopes_metal

    if can_use_crm_metal(q_v) and q_v.numel() > 0:
        (
            iso.q_v_18o,
            iso.q_v_hdo,
            iso.d18o_precip_permil,
            iso.dd_precip_permil,
            iso.dexcess_permil,
            iso.d18o_snow_permil,
            iso.dd_snow_permil,
            iso.snow_iso_weight,
        ) = dispatch_water_isotopes_metal(
            q_v_18o=iso.q_v_18o, q_v_hdo=iso.q_v_hdo,
            d18o_precip=iso.d18o_precip_permil, dd_precip=iso.dd_precip_permil,
            d18o_snow=iso.d18o_snow_permil, dd_snow=iso.dd_snow_permil,
            snow_iso_weight=iso.snow_iso_weight,
            q_v=q_v, temp_c=temp_c, rho_d=rho_d, dz_c=dz_c,
            surf_type=surf_type, t_sfc=t_sfc, evap_cell=evap_cell,
            rain_cell=rain_cell, snow_cell=snow_cell, dt=float(dt),
            rh_sfc=rh_sfc, u10_cell=u10_cell, lai_cell=lai_cell,
            surf_ocean_id=int(SURF_OCEAN),
            kappa_drop_18o=float(KAPPA_DROP_18O),
            kappa_drop_hdo=float(KAPPA_DROP_HDO),
            qv_old=qv_old, h_ocn=h_ocn, mix_m=mix_m,
        )
        return
    fn = maybe_cuda_compile(_step_water_isotopes_core, device=q_v.device)
    (
        iso.q_v_18o,
        iso.q_v_hdo,
        iso.d18o_precip_permil,
        iso.dd_precip_permil,
        iso.dexcess_permil,
        iso.d18o_snow_permil,
        iso.dd_snow_permil,
        iso.snow_iso_weight,
    ) = fn(
        iso.q_v_18o, iso.q_v_hdo, iso.d18o_precip_permil, iso.dd_precip_permil,
        iso.d18o_snow_permil, iso.dd_snow_permil, iso.snow_iso_weight,
        q_v, temp_c, rho_d, dz_c, surf_type, t_sfc, evap_cell, rain_cell, snow_cell,
        float(dt), rh_sfc, u10_cell, lai_cell, qv_old, h_ocn, mix_m,
    )
