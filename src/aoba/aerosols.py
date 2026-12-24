"""Map-Free Natural Aerosols: Sea Salt, Marine DMS Sulfate, and Wildfire Carbonaceous Smoke (BC/OC).

Extends AOBA's prognostic mineral dust (`dust.py`) with 4 fully interactive, map-free natural
aerosol mass mixing ratios `[Nz, N_cells]` [kg kg^-1] (`enable_natural_aerosols = false` by default):

1. **Sea-Salt Aerosol (`q_ss`)** (Jaeglé et al., 2011, *Atmos. Chem. Phys.*, 11, 3137-3157,
   Eq. 4; Gong, 2003):
   - SST-modulated whitecap emission `F_ss ~ (1 - f_ice) * f(SST) * u_10^3.41` over open ocean.
2. **Marine DMS-Derived Sulfate (`q_so4`)** (Kloster et al., 2006, *Biogeosciences*, 3, 29-51;
   Simó & Dachs, 2002; Wanninkhof, 2014 / Orr et al., 2017, Table 1 DMS Schmidt polynomial):
   - Seawater DMS diagnosed from FlexPFT surface chlorophyll (`ogcm.bgc.chl[0]` when active,
     or SST/insolation open-ocean proxy otherwise), transferred via wind-driven air-sea gas
     exchange and oxidized to hygroscopic nss-SO4 (marine stratocumulus CCN feedback!).
3. **Wildfire Black Carbon (`q_bc`) & Organic Carbon (`q_oc`)** (Thonicke et al., 2010,
   *Biogeosciences*, 7, 1991-2011):
   - Directly coupled to autonomous wildfire pyrogenic emission fluxes (`land_carbon.fire_bc_kg_m2s`,
     `land_carbon.fire_oc_kg_m2s`).

All 4 tracers are advected conservatively by host SCVT Zalesak FCT (`fct_advect_scvt_batch`),
subject to unconditionally stable implicit gravitational settling, exponential wet scavenging,
and dry deposition, and diagnose both 550 nm Aerosol Optical Depth (AOD) and hygroscopic CCN
number concentration for 2-moment cloud microphysics.

Optional radionuclide tracers (`enable_radionuclide_tracers`): 222Rn emitted by soils and its decay product 210Pb,
which attaches to submicron aerosol and is removed like sulfate. They test vertical transport and wet removal against
surface and deposition records (Jacob et al., 1997, *J. Geophys. Res.*, 102, 5953-5970). Budget accumulators
(`budget_acc`) collect emission, dry and wet deposition of every aerosol species, dust and 210Pb each step.

AOBA Formulation Reference: Sec. 10.4, Eq. (10.4) (Natural Sea-Salt, DMS Sulfate, Wildfire BC/OC & BVOC SOA).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch

from aoba import constants as C
from aoba.kernels import (
    can_use_elem_metal,
    dispatch_aerosol_bc_aging_arg00_ccn_metal,
    dispatch_aerosol_plume_metal,
    dispatch_aerosol_rainout_metal,
    dispatch_natural_aerosol_4sp_metal,
    get_active_gpu_backend,
)
from aoba.dust import mix_column_implicit_
from aoba.surface import SURF_LAND, SURF_OCEAN

# Sea-salt emission & removal (Jaeglé et al., 2011, Eq. 4)
SEASALT_C0: float = 2.00e-13        # Base mass flux prefactor [kg m^-2 s^-1 (m/s)^-3.41] at synoptic-resolving <=120 km grid
SEASALT_V_SETTLE: float = 0.004    # Effective gravitational settling speed [m s^-1]
SEASALT_V_DRY: float = 0.005       # Surface dry deposition velocity [m s^-1]
SEASALT_WET_SCAV: float = 0.42     # Below-cloud wet scavenging [m^2 kg^-1] (Croft et al., 2010)

# Marine DMS -> SO4 emission & oxidation (Kloster et al., 2006; Orr et al., 2017 Table 1)
DMS_SC_A: float = 2855.7
DMS_SC_B: float = -177.63
DMS_SC_C: float = 6.0438
DMS_SC_D: float = -0.11645
DMS_SC_E: float = 0.00094743
DMS_KW_COEFF: float = 6.97e-7      # Wanninkhof (2014) transfer prefactor [m s^-1 / (m/s)^2]
DMS_TO_SO4_YIELD: float = 0.75     # Fraction of oxidized marine DMS yielding nss-SO4 particles (Kloster et al., 2006; Quinn et al., 2017) [-]
M_SO4_KG_MOL: float = 0.09606      # Molar mass of SO4^2- [kg mol^-1]
SO4_V_SETTLE: float = 0.0004       # Fine-mode sulfate settling speed [m s^-1]
SO4_V_DRY: float = 0.0004          # Sulfate dry deposition velocity [m s^-1]
SO4_WET_SCAV: float = 0.21         # Hygroscopic sulfate wet scavenging [m^2 kg^-1]

# Wildfire BC & OC removal (fine carbonaceous smoke)
BC_V_SETTLE: float = 0.0002        # Fine BC settling speed [m s^-1]
BC_V_DRY: float = 0.0010           # BC dry deposition velocity [m s^-1]
BC_WET_SCAV: float = 0.30          # Hydrophobic->aged BC wet scavenging [m^2 kg^-1]
BC_AGE_TAU_S: float = 1.5 * C.SECONDS_PER_DAY  # Hydrophobic -> hydrophilic BC coating timescale (~1.5 d)
BC_FIRE_PHIL_INIT: float = 0.20    # Fresh wildfire BC hydrophilic coated fraction [-]
BC_ANTHRO_PHIL_INIT: float = 0.15  # Fresh anthropogenic/fossil BC hydrophilic fraction [-]
OC_WET_SCAV: float = 0.29          # Partially hydrophilic OC wet scavenging [m^2 kg^-1]

# Radionuclide tracers [atoms kg^-1 dry air] (Jacob et al., 1997, as used in Zhang et al., 2021, ACP 21, 1861)
RN222_LAMBDA_S: float = math.log(2.0) / (3.8235 * 86400.0)            # 222Rn decay constant [s^-1]
PB210_LAMBDA_S: float = math.log(2.0) / (22.20 * 365.25 * 86400.0)    # 210Pb decay constant [s^-1]
RN222_EMIS_LAND: float = 1.0e4      # Land 60S-60N: 1 atom cm^-2 s^-1 [atoms m^-2 s^-1]
RN222_EMIS_LOW: float = 50.0        # Oceans, and land at 60-70 degrees: 0.005 atom cm^-2 s^-1 [atoms m^-2 s^-1]
RN222_FROZEN_FACTOR: float = 1.0 / 3.0  # Land emission is cut threefold below 0 C (frozen soil)

# Order of the rows of `budget_acc` [kg m^-2 for aerosols and dust; atoms m^-2 for 222Rn and 210Pb]
AEROSOL_SPECIES: tuple[str, ...] = ("ss", "so4", "bc", "oc")
# In-plume (convective) scavenging ratios: share of a tracer in the updraft that sits in its condensate, for soluble
# accumulation/coarse and insoluble modes (Stier et al., 2005, ACP 5, 1125, Table 3, convective clouds)
PLUME_R_SOLUBLE: float = 0.99
PLUME_R_INSOLUBLE: float = 0.40
MAX_AEROSOL_PLUME_SUBSTEPS: int = 32
# In-cloud scavenging (rainout) of layer clouds: first-order loss over the precipitating share of the layer (Giorgi and
# Chameides, 1986; Jacob et al., 2000; Liu et al., 2001; as written in Luo et al., 2019, GMD 12, 3439, Eq. 1-2)
RAINOUT_K_MIN_S: float = 1.0e-4      # Minimum conversion rate of cloud water to precipitation [s^-1]
RAINOUT_L_CLOUD: float = 1.0e-3      # Condensed water inside precipitating cloud, 1 g m^-3 [kg m^-3]
RAINOUT_T_ICE_K: float = 238.15      # Layer clouds are ice only below -35 C, mixed-phase up to 0 C [K]
# Share of the tracer in cloudy air that sits in the condensate, for liquid, mixed-phase and ice layer clouds
# (Stier et al., 2005, ACP 5, 1125, Table 3)
RAINOUT_R_ACC_SOLUBLE: tuple[float, float, float] = (0.85, 0.75, 0.10)
RAINOUT_R_COARSE_SOLUBLE: tuple[float, float, float] = (0.99, 0.75, 0.10)
RAINOUT_R_INSOLUBLE: tuple[float, float, float] = (0.40, 0.40, 0.10)
# Below-cloud scavenging coefficients for rain and snow [m^2 kg^-1] (Croft et al., 2009, ACP 9, 4653, Table 1)
WASHOUT_ACC: tuple[float, float] = (1.0e-3, 5.0e-3)
WASHOUT_COARSE: tuple[float, float] = (1.0e-1, 5.0e-3)
BUDGET_FIELDS: tuple[str, ...] = (
    tuple(f"emis_{sp}" for sp in AEROSOL_SPECIES)
    + tuple(f"drydep_{sp}" for sp in AEROSOL_SPECIES)
    + tuple(f"wetdep_{sp}" for sp in AEROSOL_SPECIES)
    + ("emis_dust", "drydep_dust", "wetdep_dust", "emis_rn222", "drydep_pb210", "wetdep_pb210")
)
_B = {k: i for i, k in enumerate(BUDGET_FIELDS)}

# Dry 550 nm Mass Extinction Efficiencies [m^2 kg^-1] (Chin et al., 2002 Table 2; Kinne et al., 2006)
# At typical marine RH = 80%, hygroscopic growth f(RH) raises effective wet MEE to ~3465 (SS), ~7220 (SO4), ~4416 (OC).
MEE_SS_550: float = 1350.0         # Dry sea salt (accumulation + coarse mode mass-weighted, Kinne et al., 2006)
MEE_SO4_550: float = 3800.0        # Dry sulfate (hygroscopic scattering, SSA_dry ~ 0.99)
MEE_BC_550: float = 10000.0        # Black carbon (hydrophobic, strongly absorbing, SSA ~ 0.25)
MEE_OC_550: float = 3200.0         # Dry organic carbon / SOA (moderately hygroscopic, SSA_dry ~ 0.92)

# Hygroscopic optical growth parameters f_i(RH) = min((1 - clamp(RH, 0, 0.95))^(-gamma_i), f_max_i)
# (Kasten, 1969; Tang & Munkelwitz, 1994; Chin et al., 2002 Table 2)
HYGRO_RH_MAX: float = 0.95
HYGRO_GAMMA_SS: float = 0.52       # f_ss(80%) = 2.31, f_ss(90%) = 3.31, cap 4.5
HYGRO_GAMMA_SO4: float = 0.40      # f_so4(80%) = 1.90, f_so4(90%) = 2.51, cap 3.2
HYGRO_GAMMA_BC: float = 0.00       # Hydrophobic fresh/aged BC: f_bc = 1.0
HYGRO_GAMMA_OC: float = 0.20       # f_oc(80%) = 1.38, f_oc(90%) = 1.58, cap 1.9
HYGRO_MAX_SS: float = 4.2
HYGRO_MAX_SO4: float = 3.2
HYGRO_MAX_BC: float = 1.0
HYGRO_MAX_OC: float = 1.9
G_WATER_SW: float = 0.78           # Asymmetry factor of condensed hygroscopic aerosol water [-]

# Wildfire buoyant smoke plume injection height (Freitas et al., 2007; Val Martin et al., 2012)
FIRE_PLUME_IB_MIN_KW_M: float = 10.0
FIRE_PLUME_Z_BASE_M: float = 300.0
FIRE_PLUME_Z_SCALE_M: float = 220.0
FIRE_PLUME_Z_MAX_M: float = 3500.0

# Single-scattering albedo, asymmetry g, & LW absorption [m^2 kg^-1] (Bond & Bergstrom, 2006; Kinne et al., 2006)
SSA_SS_SW: float = 0.99
SSA_SO4_SW: float = 0.99
SSA_BC_SW: float = 0.25
SSA_OC_SW: float = 0.92
G_SS_SW: float = 0.76
G_SO4_SW: float = 0.70
G_BC_SW: float = 0.35
G_OC_SW: float = 0.70
LW_K_ABS_SS: float = 80.0
LW_K_ABS_SO4: float = 120.0
LW_K_ABS_BC: float = 75.0
LW_K_ABS_OC: float = 180.0

# Biogenic VOC (isoprene + monoterpene) -> SOA yield (Guenther et al., 2012 MEGAN; Hallquist et al., 2009)
BVOC_SOA_BASE_KGM2S: float = 3.0e-10  # Pre-industrial biogenic SOA source (~65-80 Tg SOA/yr; AeroCom Phase II)


@dataclass
class NaturalAerosolState:
    """Prognostic 3D natural aerosol mass mixing ratios `[Nz, N_cells]` [kg kg^-1] & AOD diagnostics."""

    q_ss: torch.Tensor             # Sea salt [kg kg^-1]
    q_so4: torch.Tensor            # Marine DMS-derived nss-sulfate [kg kg^-1]
    q_bc: torch.Tensor             # Wildfire black carbon [kg kg^-1]
    q_oc: torch.Tensor             # Wildfire organic carbon + biogenic SOA [kg kg^-1]

    # 2D Diagnostics [N_cells]
    aod_ss: torch.Tensor           # 550 nm Sea-salt AOD [-]
    aod_so4: torch.Tensor          # 550 nm Sulfate AOD [-]
    aod_bc: torch.Tensor           # 550 nm Black-carbon AOD [-]
    aod_oc: torch.Tensor           # 550 nm Organic-carbon / SOA AOD [-]
    emis_ss_kgm2s: torch.Tensor    # Sea-salt emission flux [kg m^-2 s^-1]
    emis_so4_kgm2s: torch.Tensor   # DMS-derived SO4 source flux [kg m^-2 s^-1]
    ccn_aero_m3: torch.Tensor      # Lowest-layer hygroscopic CCN proxy from SS + SO4 + OC [m^-3]
    ccn_aero_3d_m3: torch.Tensor | None = None  # 3D hygroscopic CCN proxy [Nz, N_cells] [m^-3]
    inp_bc_3d: torch.Tensor | None = None       # 3D black-carbon INP enhancement factor [Nz, N_cells] [-]
    emis_soa_kgm2s: torch.Tensor | None = None  # Biogenic forest BVOC -> SOA mass flux [kg m^-2 s^-1]
    dep_bc_kgm2s: torch.Tensor | None = None    # Total BC wet+dry deposition flux to surface [kg m^-2 s^-1]
    f_bc_phil: torch.Tensor | None = None       # Hydrophilic aged BC mass fraction [Nz, N_cells] [0..1]
    budget_acc: torch.Tensor | None = None      # Time integrals of the `BUDGET_FIELDS` fluxes since the last read [F, N_cells]
    budget_acc_s: torch.Tensor | None = None    # Time covered by `budget_acc` [s] (0-dim)
    q_rn222: torch.Tensor | None = None         # 222Rn [atoms kg^-1] [Nz, N_cells]
    q_pb210: torch.Tensor | None = None         # 210Pb [atoms kg^-1] [Nz, N_cells]


def init_natural_aerosol_state(
    nz: int,
    n_cells: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> NaturalAerosolState:
    """Initialize zero/clean 3D natural aerosol state."""
    z3 = torch.zeros((nz, n_cells), device=device, dtype=dtype)
    z2 = torch.zeros(n_cells, device=device, dtype=dtype)
    return NaturalAerosolState(
        q_ss=z3.clone(),
        q_so4=z3.clone(),
        q_bc=z3.clone(),
        q_oc=z3.clone(),
        aod_ss=z2.clone(),
        aod_so4=z2.clone(),
        aod_bc=z2.clone(),
        aod_oc=z2.clone(),
        emis_ss_kgm2s=z2.clone(),
        emis_so4_kgm2s=z2.clone(),
        ccn_aero_m3=z2.clone(),
        ccn_aero_3d_m3=z3.clone(),
        inp_bc_3d=z3.clone(),
        emis_soa_kgm2s=z2.clone(),
        dep_bc_kgm2s=z2.clone(),
        f_bc_phil=torch.zeros_like(z3),
        budget_acc=torch.zeros((len(BUDGET_FIELDS), n_cells), device=device, dtype=dtype),
        budget_acc_s=torch.zeros((), device=device, dtype=dtype),
    )


def init_radionuclide_tracers(aero: NaturalAerosolState, lat_cell_rad: torch.Tensor) -> None:
    """Add zero 222Rn and 210Pb fields and the static latitude dependence of the 222Rn source."""
    z3 = torch.zeros_like(aero.q_ss)
    aero.q_rn222 = z3.clone()
    aero.q_pb210 = z3.clone()
    lat = torch.abs(torch.rad2deg(lat_cell_rad.to(device=z3.device, dtype=torch.float64)))
    # Source [atoms m^-2 s^-1]: land full to 60 degrees and low to 70; oceans low to 70; none poleward (Jacob et al., 1997)
    land = torch.where(lat <= 60.0, RN222_EMIS_LAND, torch.where(lat <= 70.0, RN222_EMIS_LOW, 0.0))
    ocean = torch.where(lat <= 70.0, RN222_EMIS_LOW, 0.0)
    aero._rn_src_land = land.to(z3.dtype)
    aero._rn_src_ocean = ocean.to(z3.dtype)


def read_budget_means(aero: NaturalAerosolState) -> dict[str, torch.Tensor]:
    """Mean fluxes since the last call (`BUDGET_FIELDS` per second), then restart the accumulation."""
    if aero.budget_acc is None or aero.budget_acc_s is None:
        return {}
    inv = 1.0 / torch.clamp(aero.budget_acc_s, min=1.0e-6)
    out = {k: aero.budget_acc[i] * inv for i, k in enumerate(BUDGET_FIELDS)}
    aero.budget_acc = torch.zeros_like(aero.budget_acc)
    aero.budget_acc_s = torch.zeros_like(aero.budget_acc_s)
    return out


_ARG00_MODE_CONSTS_CACHE: dict[tuple[str, int, bool, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_arg00_mode_consts(dev: torch.device, dtype: torch.dtype, has_dust: bool, ndim: int):
    from aoba.runtime import resolve_device_index

    key = (dev.type, resolve_device_index(dev), bool(has_dust), ndim)
    hit = _ARG00_MODE_CONSTS_CACHE.get(key)
    if hit is not None:
        return hit
    # (kappa, r_g [m], sigma_g, rho_p [kg m^-3]): bimodal sea spray (film + jet), sulfate, organic carbon, black carbon
    specs = [
        (1.10, 0.95e-7, 1.6, 2165.0),
        (1.10, 7.5e-7, 2.0, 2165.0),
        (0.65, 7.0e-8, 1.8, 1770.0),
        (0.16, 4.5e-8, 1.8, 1400.0),
        (0.10, 4.0e-8, 1.8, 1800.0),
    ]
    if has_dust:
        specs.append((0.03, 3.5e-7, 2.0, 2650.0))
    import math
    sqrt2_3 = 3.0 / math.sqrt(2.0)
    m_part_inv = []
    sm_coef = []
    f1_l = []
    f2_l = []
    inv_sig_den = []
    for kappa, rg, sig, rho_p in specs:
        ln_s = math.log(sig)
        mp = (4.0 / 3.0) * math.pi * rho_p * (rg ** 3) * math.exp(4.5 * ln_s * ln_s)
        m_part_inv.append(1.0 / mp)
        sm_coef.append((2.0 / math.sqrt(kappa)) * ((1.0 / (3.0 * rg)) ** 1.5))
        f1_l.append(0.5 * math.exp(2.5 * ln_s * ln_s))
        f2_l.append(1.0 + 0.25 * ln_s)
        inv_sig_den.append(1.0 / (sqrt2_3 * ln_s))
    view_sh = (len(specs),) + (1,) * ndim
    out = (
        torch.tensor(m_part_inv, device=dev, dtype=dtype).view(view_sh),
        torch.tensor(sm_coef, device=dev, dtype=dtype).view(view_sh),
        torch.tensor(f1_l, device=dev, dtype=dtype).view(view_sh),
        torch.tensor(f2_l, device=dev, dtype=dtype).view(view_sh),
        torch.tensor(inv_sig_den, device=dev, dtype=dtype).view(view_sh),
    )
    _ARG00_MODE_CONSTS_CACHE[key] = out
    return out


def _compute_arg00_ccn_core(
    rho_d: torch.Tensor,
    q_stack: torch.Tensor,  # [M_modes, ...]
    f_phil: torch.Tensor,
    t_c: torch.Tensor,
    p_c: torch.Tensor,
    w_t: torch.Tensor,
    m_part_inv: torch.Tensor,
    sm_coef: torch.Tensor,
    f1_v: torch.Tensor,
    f2_v: torch.Tensor,
    inv_sig_den: torch.Tensor,
    max_ccn_m3: float,
) -> torch.Tensor:
    import math

    rho_a = torch.clamp(rho_d, min=0.02)
    tc_c = t_c - float(C.T_FREEZE)
    es = 611.2 * torch.exp(torch.clamp(17.67 * tc_c / torch.clamp(t_c - 29.65, min=20.0), min=-30.0, max=10.0))
    r_v = float(C.R_D / C.EPS_WATER)
    rho_w = 1000.0
    a_kel = (2.0 * 0.075) / (rho_w * r_v * t_c)
    dv = 2.11e-5 * torch.pow(t_c / float(C.T_FREEZE), 1.94) * (101325.0 / p_c)
    ka = 2.4e-2 + 7.5e-5 * tc_c
    g_grow = 1.0 / (
        (rho_w * r_v * t_c) / torch.clamp(es * dv, min=1.0e-12)
        + (float(C.L_V0) * rho_w / (ka * t_c)) * ((float(C.L_V0) / (r_v * t_c)) - 1.0)
    )
    alpha_w = torch.clamp(
        (float(C.GRAVITY) * float(C.L_V0) / (float(C.CP_D) * r_v * t_c * t_c) - float(C.GRAVITY) / (float(C.R_D) * t_c))
        * w_t,
        min=1.0e-8,
    )
    gamma_arg = (
        (p_c / torch.clamp(float(C.EPS_WATER) * es, min=1.0e-6))
        + (float(C.L_V0) ** 2) / (float(C.CP_D) * r_v * t_c * t_c)
    ) / rho_a

    aw_over_g = alpha_w / torch.clamp(g_grow, min=1.0e-15)
    zeta = (2.0 / 3.0) * a_kel * torch.sqrt(aw_over_g)
    eta_num = torch.pow(aw_over_g, 1.5) / (2.0 * math.pi * rho_w * gamma_arg)

    # Apply hydrophilic BC scaling on index 3 cleanly without branching inside mode tensor
    q_pos = torch.clamp(q_stack, min=0.0)
    mass_c = rho_d.unsqueeze(0) * q_pos
    n_i = mass_c * m_part_inv
    # Scale mode 3 (BC) by f_phil at computation step: equivalent since linearity in q_bc
    # Wait: f_phil applied before calling _compute_arg00_ccn_core via q_bc * f_phil!
    sm_i = sm_coef * torch.pow(a_kel, 1.5).unsqueeze(0)
    sm_sq = torch.clamp(sm_i * sm_i, min=1.0e-12)
    eta_i = eta_num.unsqueeze(0) / torch.clamp(n_i, min=1.0e-3)
    zeta_u = zeta.unsqueeze(0)
    term_i = (f1_v * torch.pow(zeta_u / eta_i, 1.5) + f2_v * torch.pow(sm_sq / (eta_i + 3.0 * zeta_u), 0.75)) / sm_sq
    active_m = n_i > 1.0
    inv_smax2 = torch.where(active_m, term_i, 0.0).sum(dim=0)

    has_any = inv_smax2 > 1.0e-6
    s_max = torch.where(has_any, torch.rsqrt(torch.clamp(inv_smax2, min=1.0e-6)), 1.0e-6)
    u_i = torch.log(torch.clamp(sm_i / torch.clamp(s_max.unsqueeze(0), min=1.0e-8), min=1.0e-4, max=1.0e4)) * inv_sig_den
    frac_i = 0.5 * torch.erfc(u_i)
    n_act = torch.where(has_any.unsqueeze(0) & active_m, n_i * frac_i, 0.0).sum(dim=0)
    return torch.clamp(n_act, min=0.0, max=max_ccn_m3)


def compute_arg00_ccn_m3(
    rho_d: torch.Tensor,
    q_ss: torch.Tensor,
    q_so4: torch.Tensor,
    q_bc: torch.Tensor,
    q_oc: torch.Tensor,
    f_bc_phil: torch.Tensor | None = None,
    q_dust: torch.Tensor | None = None,
    temp_3d: torch.Tensor | None = None,
    pres_3d: torch.Tensor | None = None,
    w_eff: float | torch.Tensor = 0.4,
    max_ccn_m3: float = 5.0e9,
) -> torch.Tensor:
    """Compute multimodal CCN activation concentration [m^-3] via Abdul-Razzak & Ghan (2000).

    Solves vapor-competition maximum supersaturation S_max across sea salt, sulfate,
    organic carbon/SOA, aged hydrophilic black carbon, and optional mineral dust modes.
    AOBA Formulation Sec. 10.4.
    """
    from aoba.runtime import maybe_cuda_compile

    t_c = torch.clamp(temp_3d, min=200.0, max=340.0) if temp_3d is not None else torch.full_like(rho_d, 285.0)
    p_c = (
        torch.clamp(pres_3d, min=5000.0, max=120000.0)
        if pres_3d is not None
        else torch.clamp(rho_d * float(C.R_D) * t_c, min=5000.0, max=120000.0)
    )
    w_t = torch.clamp(w_eff, min=0.05, max=20.0) if isinstance(w_eff, torch.Tensor) else torch.full_like(rho_d, max(float(w_eff), 0.05))
    f_phil = torch.clamp(f_bc_phil, 0.0, 1.0) if f_bc_phil is not None else 0.5
    q_ss_pos = torch.clamp(q_ss, min=0.0)
    q_bc_eff = torch.clamp(q_bc, min=0.0) * f_phil
    # Bimodal sea-spray partitioning (Quinn et al., 2017; Grythe et al., 2014): 0.25% film-drop accumulation + 99.75% coarse jet-drop
    q_list = [0.0025 * q_ss_pos, 0.9975 * q_ss_pos, q_so4, q_oc, q_bc_eff]
    has_dust = q_dust is not None
    if q_dust is not None:
        q_list.append(q_dust)
    q_stack = torch.stack(q_list, dim=0)
    m_part_inv, sm_coef, f1_v, f2_v, inv_sig_den = _get_arg00_mode_consts(
        rho_d.device, rho_d.dtype, has_dust, rho_d.ndim
    )
    fn = maybe_cuda_compile(_compute_arg00_ccn_core, device=rho_d.device)
    return fn(
        rho_d, q_stack, rho_d, t_c, p_c, w_t,
        m_part_inv, sm_coef, f1_v, f2_v, inv_sig_den, float(max_ccn_m3),
    )


def compute_bvoc_soa_emission(
    surf_type: torch.Tensor,
    lai_cell: torch.Tensor,
    t_canopy_k: torch.Tensor,
    sw_par_wm2: torch.Tensor,
) -> torch.Tensor:
    """Map-free biogenic terpene/isoprene -> SOA mass source (Guenther et al., 2012 MEGAN; Tunved et al., 2006)."""
    from aoba.surface import SURF_LAND

    is_land = (surf_type == SURF_LAND).to(lai_cell.dtype)
    f_canopy = 1.0 - torch.exp(-0.5 * torch.clamp(lai_cell, min=0.0))
    # Monoterpene/isoprene Arrhenius response centered at 303.15 K (clamped to avoid extremes)
    t_c = torch.clamp(t_canopy_k - 273.15, min=-20.0, max=48.0)
    f_temp = torch.maximum(
        torch.exp(torch.clamp(0.09 * (t_c - 30.0), min=-5.0, max=2.0)),
        0.18 * torch.sigmoid((t_c - 2.0) / 4.0),
    )
    # Light-dependent (isoprene) + dark-pool (monoterpene) blend
    par_pos = torch.clamp(sw_par_wm2, min=0.0)
    f_light = 0.35 + 0.65 * (par_pos / (par_pos + 120.0))
    return is_land * BVOC_SOA_BASE_KGM2S * f_canopy * f_temp * f_light


# AOBA Formulation Eq. (10.4a)
def compute_hygroscopic_growth(
    rh_3d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute hygroscopic optical growth factors `f_i(RH)` for `(SS, SO4, BC, OC)` (Chin et al., 2002)."""
    one_minus_rh = torch.clamp(1.0 - torch.clamp(rh_3d, min=0.0, max=HYGRO_RH_MAX), min=1.0 - HYGRO_RH_MAX)
    f_ss = torch.clamp(torch.pow(one_minus_rh, -HYGRO_GAMMA_SS), min=1.0, max=HYGRO_MAX_SS)
    f_so4 = torch.clamp(torch.pow(one_minus_rh, -HYGRO_GAMMA_SO4), min=1.0, max=HYGRO_MAX_SO4)
    f_bc = torch.ones_like(one_minus_rh)
    f_oc = torch.clamp(torch.pow(one_minus_rh, -HYGRO_GAMMA_OC), min=1.0, max=HYGRO_MAX_OC)
    return f_ss, f_so4, f_bc, f_oc


# AOBA Formulation Eq. (10.4b)
def compute_fire_plume_top_m(fire_intensity_kw_m: torch.Tensor) -> torch.Tensor:
    """Compute wildfire buoyant smoke plume injection top height [m] from Byram intensity I_B [kW m^-1].

    Follows Freitas et al. (2007) and Val Martin et al. (2012): weak surface fires (`I_B <= 10 kW m^-1`)
    inject into the surface layer (`z_plume = 0`), while vigorous savanna and crown fires loft smoke
    across `[0, z_plume]` up to `3500 m` into the lower free troposphere.
    """
    ib = torch.clamp(fire_intensity_kw_m, min=0.0)
    z_raw = FIRE_PLUME_Z_BASE_M + FIRE_PLUME_Z_SCALE_M * torch.sqrt(ib / 100.0)
    return torch.where(
        ib > FIRE_PLUME_IB_MIN_KW_M,
        torch.clamp(z_raw, min=FIRE_PLUME_Z_BASE_M, max=FIRE_PLUME_Z_MAX_M),
        torch.zeros_like(ib),
    )


def compute_aerosol_radiative_optics(
    aero: NaturalAerosolState,
    rho_d: torch.Tensor,
    dz_c: torch.Tensor,
    rh_3d: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute 3D `[Nz, N_cells]` RH-dependent SW extinction, scattering, asymmetry*scat, & LW absorption."""
    dm = torch.clamp(rho_d * dz_c, min=0.0)
    q_ss = torch.clamp(aero.q_ss, min=0.0)
    q_so4 = torch.clamp(aero.q_so4, min=0.0)
    q_bc = torch.clamp(aero.q_bc, min=0.0)
    q_oc = torch.clamp(aero.q_oc, min=0.0)

    t_ss_dry = dm * (MEE_SS_550 * q_ss)
    t_so4_dry = dm * (MEE_SO4_550 * q_so4)
    t_bc = dm * (MEE_BC_550 * q_bc)
    t_oc_dry = dm * (MEE_OC_550 * q_oc)

    if rh_3d is not None:
        f_ss, f_so4, _, f_oc = compute_hygroscopic_growth(rh_3d)
        t_ss = t_ss_dry * f_ss
        t_so4 = t_so4_dry * f_so4
        t_oc = t_oc_dry * f_oc
    else:
        t_ss = t_ss_dry
        t_so4 = t_so4_dry
        t_oc = t_oc_dry

    # Water uptake adds pure scattering (omega_water = 1.0, g_water = 0.78), keeping dry absorption invariant
    scat_ss = t_ss - (1.0 - SSA_SS_SW) * t_ss_dry
    scat_so4 = t_so4 - (1.0 - SSA_SO4_SW) * t_so4_dry
    scat_bc = SSA_BC_SW * t_bc
    scat_oc = t_oc - (1.0 - SSA_OC_SW) * t_oc_dry

    tau_sw = t_ss + t_so4 + t_bc + t_oc
    scat_sw = scat_ss + scat_so4 + scat_bc + scat_oc
    asym_sw = (
        G_SS_SW * SSA_SS_SW * t_ss_dry + G_WATER_SW * (t_ss - t_ss_dry)
        + G_SO4_SW * SSA_SO4_SW * t_so4_dry + G_WATER_SW * (t_so4 - t_so4_dry)
        + G_BC_SW * scat_bc
        + G_OC_SW * SSA_OC_SW * t_oc_dry + G_WATER_SW * (t_oc - t_oc_dry)
    )
    tau_lw = dm * (
        LW_K_ABS_SS * q_ss
        + LW_K_ABS_SO4 * q_so4
        + LW_K_ABS_BC * q_bc
        + LW_K_ABS_OC * q_oc
    )
    return tau_sw, scat_sw, asym_sw, tau_lw


def compute_seasalt_and_dms_emissions(
    surf_type: torch.Tensor,
    sst_k: torch.Tensor,
    u10_ms: torch.Tensor,
    f_seaice: torch.Tensor,
    chl_sfc_mg_m3: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute map-free sea-salt (Jaeglé et al., 2011) & marine DMS->SO4 (Kloster et al., 2006) fluxes."""
    import math as _math

    is_ocn = (surf_type == SURF_OCEAN).to(sst_k.dtype)
    open_ocn = is_ocn * (1.0 - torch.clamp(f_seaice, 0.0, 1.0))
    tc = torch.clamp(sst_k - 273.15, min=-2.0, max=35.0)
    # Resolution-aware unresolved synoptic wind gustiness for sea-salt (Ridley et al., 2012, ACP, 12, 8185)
    n_c = int(sst_k.numel()) if sst_k.ndim == 1 else 0
    dx_host_km = _math.sqrt(4.0 * _math.pi * (6371.0 ** 2) / float(n_c)) if n_c >= 162 else 112.0
    u_gust_syn = _math.sqrt(1.44 + (3.6 * _math.log1p(max(dx_host_km - 120.0, 0.0) / 120.0)) ** 2)
    u_safe = torch.clamp(torch.hypot(u10_ms, torch.full_like(u10_ms, u_gust_syn)), min=0.0, max=40.0)
    u_dms = torch.clamp(torch.hypot(u10_ms, torch.full_like(u10_ms, 1.2)), min=0.0, max=40.0)

    # 1. Jaeglé et al. (2011, Eq. 4) SST-dependent sea-salt source [kg m^-2 s^-1]
    f_sst = torch.clamp(0.3 + tc * (0.1 + tc * (-0.0076 + 0.00021 * tc)), min=0.1, max=4.0)
    emis_ss = open_ocn * SEASALT_C0 * f_sst * torch.pow(u_safe + 1.0e-4, 3.41)

    # 2. Marine DMS concentration [nmol L^-1 = umol m^-3] -> Wanninkhof/Kloster air-sea flux -> SO4
    dms_cold = 3.8 * torch.exp(-((tc - 2.0) / 8.0) ** 2)
    if chl_sfc_mg_m3 is not None:
        # Simó & Dachs (2002) biological DMS scaling from FlexPFT Chl + subpolar/polar biogenic boost
        dms_nm = torch.clamp(1.6 + 3.4 * torch.log1p(torch.clamp(chl_sfc_mg_m3, min=0.0)) + dms_cold, min=0.6, max=13.5)
    else:
        # Map-free open-ocean baseline DMS (~3.0 nM warm subtropics, ~7.8 nM productive mid/high-lat)
        dms_nm = 2.4 + 1.8 * torch.exp(-((tc - 10.0) / 12.0) ** 2) + dms_cold

    sc_dms = DMS_SC_A + tc * (DMS_SC_B + tc * (DMS_SC_C + tc * (DMS_SC_D + tc * DMS_SC_E)))
    kw_dms = DMS_KW_COEFF * (u_dms * u_dms) * torch.sqrt(660.0 / torch.clamp(sc_dms, min=50.0))
    # DMS_w [umol m^-3] * 1e-6 [mol/umol] * kw [m/s] * yield * M_SO4 [kg/mol] -> [kg SO4 m^-2 s^-1]
    emis_so4 = open_ocn * (dms_nm * 1.0e-6) * kw_dms * DMS_TO_SO4_YIELD * M_SO4_KG_MOL
    return emis_ss, emis_so4


def _aerosol_pbl_exchange(
    rho_d: torch.Tensor, dz_c: torch.Tensor, u_star_cell: torch.Tensor, dt: float, h_pbl: float = 1200.0
) -> list[torch.Tensor]:
    """Exchange `dt rho K_z / dz` [kg m^-2] over every interface below `h_pbl`, whatever the layer thickness."""
    nz = rho_d.shape[0]
    u_st = torch.clamp(u_star_cell, min=0.05)
    exch: list[torch.Tensor] = []
    z_lo = 0.5 * dz_c[0]
    for k in range(nz - 1):
        z_up = z_lo + 0.5 * (dz_c[k] + dz_c[k + 1])
        z_int = 0.5 * (z_lo + z_up)
        z_lo = z_up
        if z_int.device.type == "cpu" and bool((z_int >= h_pbl).all()):
            break
        k_z = 0.4 * u_st * z_int * torch.clamp(1.0 - z_int / h_pbl, min=0.0) ** 2
        rho_int = 0.5 * (rho_d[k] + rho_d[k + 1])
        exch.append((dt * rho_int * k_z) / torch.clamp(0.5 * (dz_c[k] + dz_c[k + 1]), min=10.0))
    return exch


def precip_flux_profile(water_flux: torch.Tensor, rho_d: torch.Tensor, dz_c: torch.Tensor, dt: float) -> torch.Tensor:
    """Layer-mean precipitation flux `[Nz, N]` [kg m^-2 s^-1] of the host closure (`WATER_FLUX_PLANES`).

    The flux builds up from the model top with the precipitation each layer releases (`p_fall`) and loses what
    evaporates in the layer (`dq_evap`), as the falling precipitation of `_aerosol_plume_transport_core` does. Each
    layer takes the mean of the fluxes through its top and bottom faces, so the flux out of the lowest layer is the
    surface precipitation and layers above the highest precipitating cloud see none.
    """
    p_fall = torch.clamp(water_flux[8].to(rho_d.dtype), min=0.0)
    evap = torch.clamp(water_flux[9].to(rho_d.dtype), min=0.0) * torch.clamp(rho_d * dz_c, min=0.0)
    nz = int(p_fall.shape[0])
    p = torch.zeros_like(p_fall[0])
    rows: list[torch.Tensor] = [p] * nz
    for k in range(nz - 1, -1, -1):
        p_in = p + p_fall[k]
        p_out = p_in - torch.minimum(evap[k], p_in)
        rows[k] = 0.5 * (p + p_out)
        p = p_out
    return torch.stack(rows, dim=0) / float(dt)


def _aerosol_wash_factor(
    dz_c: torch.Tensor,
    precip_rate: torch.Tensor,
    alpha_wet: float | torch.Tensor,
    dt: float,
    precip_flux_k: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fraction `[Nz, N]` left by precipitation-flux-weighted wet scavenging (as in the fused kernel).

    Without `precip_flux_k` the flux in each layer is the surface precipitation times a fixed profile that reaches
    14 km; with it, the closure's own layer flux (`precip_flux_profile`).
    """
    if precip_flux_k is not None:
        rate_k = alpha_wet * torch.clamp(precip_flux_k, min=0.0)
        return torch.exp(-torch.clamp(rate_k * dt, max=20.0))
    z_rel_k = torch.cumsum(dz_c, dim=0) - 0.5 * dz_c
    u_z = torch.clamp(z_rel_k / 14000.0, min=0.0, max=1.0)
    w_wash = torch.where(z_rel_k < 14000.0, torch.exp(-4.0 * u_z * u_z) * (1.0 - u_z), torch.zeros_like(u_z))
    rate = alpha_wet * torch.clamp(precip_rate, min=0.0)
    return torch.exp(-torch.clamp(rate.unsqueeze(0) * w_wash * dt, max=20.0))


def _settle_dry_column(
    q: torch.Tensor, m_k: torch.Tensor, rho_d: torch.Tensor, v_settle: float, v_dry: float, dt: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-down implicit settling with dry deposition at the surface; returns `(q, flux to the surface [per m^2 s])`."""
    nz = q.shape[0]
    flux_above = torch.zeros_like(q[0])
    out_layers: list[torch.Tensor] = [torch.empty(0)] * nz
    for k in range(nz - 1, -1, -1):
        v_bot = (v_settle + v_dry) if k == 0 else v_settle
        sink = dt * rho_d[k] * v_bot
        q_k = (m_k[k] * q[k] + dt * flux_above) / (m_k[k] + sink)
        flux_above = rho_d[k] * v_bot * q_k
        out_layers[k] = q_k
    return torch.stack(out_layers, dim=0), flux_above


def _step_single_aerosol_column(
    q: torch.Tensor,
    rho_d: torch.Tensor,
    dz_c: torch.Tensor,
    emis_sfc: torch.Tensor,
    precip_rate: torch.Tensor,
    u_star_cell: torch.Tensor,
    v_settle: float,
    v_dry: float,
    alpha_wet: float,
    dt: float,
    plume_top_m: torch.Tensor | None = None,
    fire_frac: torch.Tensor | None = None,
    precip_flux_k: torch.Tensor | None = None,
) -> torch.Tensor:
    """Strictly positive implicit emission (surface + buoyant fire plume) + PBL mixing + settling + wet scavenging."""
    m_k = torch.clamp(rho_d * dz_c, min=1.0e-5)
    q_cur = torch.clamp(q, min=0.0).clone()
    emis_pos = torch.clamp(emis_sfc, min=0.0)

    # 1. Inject surface emission into k = 0 and buoyant wildfire plume uniformly across [0, z_plume]
    if plume_top_m is not None:
        zp = torch.clamp(plume_top_m, min=0.0)
        f_loft = torch.clamp(fire_frac, 0.0, 1.0) if fire_frac is not None else torch.ones_like(zp)
        has_plume = (zp > 0.0) & (f_loft > 0.0)
        emis_loft = torch.where(has_plume, emis_pos * f_loft, torch.zeros_like(emis_pos))
        emis_grd = emis_pos - emis_loft
        q_cur[0] = q_cur[0] + (dt * emis_grd) / m_k[0]
        z_top_k = torch.cumsum(dz_c, dim=0)
        z_bot_k = z_top_k - dz_c
        zp_2d = zp.unsqueeze(0)
        z_cov = torch.clamp(torch.minimum(zp_2d, z_top_k[-1:]), min=1.0)
        dz_ov = torch.clamp(torch.minimum(z_top_k, zp_2d) - z_bot_k, min=0.0)
        q_cur = q_cur + (dt * emis_loft.unsqueeze(0) * (dz_ov / z_cov)) / m_k
    else:
        q_cur[0] = q_cur[0] + (dt * emis_pos) / m_k[0]

    # 2. Implicit PBL turbulent mixing over every interface below 1.2 km, whatever the layer thickness
    mix_column_implicit_(q_cur, m_k, _aerosol_pbl_exchange(rho_d, dz_c, u_star_cell, dt))

    # 3. Top-down implicit gravitational settling + surface dry deposition (unconditionally stable)
    q_post, _ = _settle_dry_column(q_cur, m_k, rho_d, v_settle, v_dry, dt)

    # 4. Precipitation-flux-weighted wet scavenging restricted to tropospheric column (< 14 km)
    q_post = q_post * _aerosol_wash_factor(dz_c, precip_rate, alpha_wet, dt, precip_flux_k)
    return torch.clamp(q_post, min=0.0, max=1.0e-3)


def _aerosol_deposition(
    q_pre: torch.Tensor,
    q_post: torch.Tensor,
    m_k: torch.Tensor,
    rho_0: torch.Tensor,
    wash_0: torch.Tensor,
    v_bot_0: float,
    emis: torch.Tensor,
    dt: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dry and wet deposition `[N]` of one column step from its start and end states.

    The dry flux is the implicit surface flux, from the lowest layer before its washout. Wet removal is the rest of the
    column loss, summed layer by layer so float32 round-off does not swamp it.
    """
    loss = ((m_k * (q_pre - q_post)).sum(dim=0) + dt * torch.clamp(emis, min=0.0)) / dt
    dry = rho_0 * v_bot_0 * q_post[0] / torch.clamp(wash_0, min=1.0e-20)
    dry = torch.clamp(torch.minimum(dry, loss), min=0.0)
    return dry, torch.clamp(loss - dry, min=0.0)


def _aerosol_plume_transport_core(
    q: torch.Tensor,             # [n_tr, Nz, N] tracer mixing ratios
    rho_d: torch.Tensor,
    dz_c: torch.Tensor,
    water_flux: torch.Tensor,    # [11, Nz, N] host closure fluxes (water_isotopes.WATER_FLUX_PLANES)
    r_scav: torch.Tensor,        # [n_tr, N] in-plume scavenging ratio R
    max_substeps: int = MAX_AEROSOL_PLUME_SUBSTEPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Carry tracers with the host closure's convective plume; returns `(q_new, wet [n_tr, N] per step)`.

    PyTorch twin of the `aerosol_plume_col` GPU kernel. The updraft takes the share `1 - w_keep` of its air from each
    layer, sheds it into the layer above and sinks the same air mass back down (compensating subsidence), as the water
    of `water_isotopes._step_convective_isotopes_core` does. Inside the updraft the share `R * E` of the tracer goes
    into precipitation, with `E = dq_out_u / dq_cond_u` the share of the updraft condensate that rains out (Stier et
    al., 2005, Eq. 6-7). That tracer falls with the precipitation; evaporation in a layer releases the evaporated share
    of it (Stier et al., 2005, Eq. 11-12), and the rest reaches the ground. The column closes to round-off.
    """
    m_up, w_keep, dq_cond_u, dq_out_u = water_flux[1], water_flux[2], water_flux[3], water_flux[4]
    p_fall, dq_evap = water_flux[8], water_flux[9]
    n_tr, nz = int(q.shape[0]), int(q.shape[1])
    dm = torch.clamp(rho_d * dz_c, min=1.0e-12)
    fp = torch.where(dq_cond_u > 1.0e-12, torch.clamp(dq_out_u / torch.clamp(dq_cond_u, min=1.0e-12), 0.0, 1.0),
                     torch.zeros_like(dq_cond_u))
    chi = torch.clamp(q, min=0.0).clone()
    m_pos = torch.clamp(m_up, min=0.0)
    lo = torch.zeros_like(dm)
    lo[:-1] = lo[:-1] + m_pos[:-1] * (1.0 - w_keep[:-1])
    lo[1:] = lo[1:] + m_pos[:-1]
    n_sub = torch.clamp(torch.ceil((lo / dm).amax(dim=0) / 0.9), 1.0, float(max_substeps))
    sc = torch.zeros_like(chi)
    z0 = torch.zeros_like(chi[:, 0])
    for j in range(int(n_sub.max())):
        act = (n_sub > float(j)).to(chi.dtype) / n_sub
        dlt = torch.zeros_like(chi)
        chi_u = z0
        for k in range(nz - 1):
            on = m_up[k] > 0.0
            c_mix = torch.where(on, w_keep[k] * chi_u + (1.0 - w_keep[k]) * chi[:, k], z0)
            s_k = r_scav * fp[k] * c_mix
            chi_u = torch.where(on, torch.clamp(c_mix - s_k, min=0.0), z0)
            ma = torch.where(on, m_up[k] * act, torch.zeros_like(act))
            down = chi[:, k + 1]
            dlt[:, k] = dlt[:, k] - ma * (c_mix - down)
            dlt[:, k + 1] = dlt[:, k + 1] + ma * (chi_u - down)
            sc[:, k + 1] = sc[:, k + 1] + ma * s_k
        chi = torch.clamp(chi + dlt / dm, min=0.0)
    p = torch.zeros_like(dm[0])
    a = z0.clone()
    for k in range(nz - 1, -1, -1):
        p = p + torch.clamp(p_fall[k], min=0.0)
        a = a + sc[:, k]
        e = torch.minimum(torch.clamp(dq_evap[k], min=0.0) * dm[k], p)
        rel = torch.where((p > 1.0e-12) & (a > 0.0), a * e / torch.clamp(p, min=1.0e-12), torch.zeros_like(a))
        chi[:, k] = chi[:, k] + rel / dm[k]
        a = a - rel
        p = p - e
    return chi, torch.clamp(a, min=0.0)


def aerosol_plume_transport(
    q: torch.Tensor, rho_d: torch.Tensor, dz_c: torch.Tensor, water_flux: torch.Tensor, r_scav: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """`_aerosol_plume_transport_core` on the fused GPU kernel when available."""
    if q.device.type == "cuda" and q.dtype == torch.float32:
        return dispatch_aerosol_plume_metal(q, rho_d, dz_c, water_flux.to(q.dtype), r_scav, MAX_AEROSOL_PLUME_SUBSTEPS)
    return _aerosol_plume_transport_core(q, rho_d, dz_c, water_flux.to(q.dtype), r_scav)


def _aerosol_rainout_core(
    q: torch.Tensor,             # [n_tr, Nz, N] tracer mixing ratios
    rho_d: torch.Tensor,
    dz_c: torch.Tensor,
    water_flux: torch.Tensor,    # [11, Nz, N] host closure fluxes (water_isotopes.WATER_FLUX_PLANES)
    r_phase: torch.Tensor,       # [3, n_tr, N] scavenged share R in liquid, mixed-phase and ice cloud
    c_wash: torch.Tensor,        # [2, n_tr] below-cloud coefficients for rain and snow [m^2 kg^-1]
    dt: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """In-cloud and below-cloud scavenging by the closure's layer precipitation; returns `(q_new, wet [n_tr, N] per step)`.

    PyTorch twin of the `aerosol_rainout_col` GPU kernel. In-cloud: with Q the precipitation a layer cloud forms
    (`q_out`), the layer loses `R f (1 - exp(-k dt))`, `k = k_min + Q / L`, over the precipitating share
    `f = Q / (k L)`. Below-cloud: `1 - exp(-c P dt)` with the layer-mean precipitation flux P. The tracer falls with
    the precipitation, and evaporation in a layer releases the evaporated share of it (Stier et al., 2005, Eq. 11-12).
    The column closes to round-off. Rain formed inside the convective plume is left to `aerosol_plume_transport`.
    """
    q_out, p_fall, dq_evap, t_cond = water_flux[7], water_flux[8], water_flux[9], water_flux[10]
    nz = int(q.shape[1])
    dm = torch.clamp(rho_d * dz_c, min=1.0e-12)
    q_l = torch.clamp(q_out, min=0.0) * rho_d / float(dt) / RAINOUT_L_CLOUD  # Q / L [s^-1]
    k_r = RAINOUT_K_MIN_S + q_l
    f_in = (q_l / k_r) * (1.0 - torch.exp(-k_r * float(dt)))
    liquid, ice = t_cond > C.T_FREEZE, t_cond <= RAINOUT_T_ICE_K
    chi = torch.clamp(q, min=0.0).clone()
    p = torch.zeros_like(dm[0])
    a = torch.zeros_like(chi[:, 0])
    for k in range(nz - 1, -1, -1):
        p_in = p + torch.clamp(p_fall[k], min=0.0)
        e = torch.minimum(torch.clamp(dq_evap[k], min=0.0) * dm[k], p_in)
        p_mean = 0.5 * (p + p_in - e)
        r = torch.where(liquid[k], r_phase[0], torch.where(ice[k], r_phase[2], r_phase[1]))
        c = torch.where(liquid[k], c_wash[0].unsqueeze(1), c_wash[1].unsqueeze(1))
        lost = chi[:, k] * (1.0 - (1.0 - r * f_in[k]) * torch.exp(-c * p_mean))
        a = a + lost * dm[k]
        rel = torch.where(p_in > 1.0e-12, a * e / torch.clamp(p_in, min=1.0e-12), torch.zeros_like(a))
        chi[:, k] = chi[:, k] - lost + rel / dm[k]
        a = a - rel
        p = p_in - e
    return chi, torch.clamp(a, min=0.0)


def aerosol_rainout(
    q: torch.Tensor, rho_d: torch.Tensor, dz_c: torch.Tensor, water_flux: torch.Tensor, r_phase: torch.Tensor,
    c_wash: torch.Tensor, dt: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`_aerosol_rainout_core` on the fused GPU kernel when available."""
    if q.device.type == "cuda" and q.dtype == torch.float32:
        return dispatch_aerosol_rainout_metal(
            q, rho_d, dz_c, water_flux.to(q.dtype), r_phase, c_wash,
            (float(dt), RAINOUT_K_MIN_S, RAINOUT_L_CLOUD, RAINOUT_T_ICE_K), float(C.T_FREEZE),
        )
    return _aerosol_rainout_core(q, rho_d, dz_c, water_flux.to(q.dtype), r_phase, c_wash, dt)


def step_radionuclides_column(
    aero: NaturalAerosolState,
    rho_d: torch.Tensor,
    dz_c: torch.Tensor,
    surf_type: torch.Tensor,
    f_seaice: torch.Tensor,
    t_air_sfc: torch.Tensor | None,
    precip_rate: torch.Tensor,
    u_star_cell: torch.Tensor,
    dt: float,
    water_flux: torch.Tensor | None = None,
    precip_flux_k: torch.Tensor | None = None,
    rainout_flux: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Advance 222Rn and 210Pb one step; returns `(222Rn emission, 210Pb dry, 210Pb wet deposition)` [atoms m^-2 s^-1].

    With `water_flux`, both also ride the convective plume (`aerosol_plume_transport`): 222Rn as an insoluble gas,
    210Pb with the soluble scavenging ratio. `precip_flux_k` (`precip_flux_profile`) sets the washout profile;
    `rainout_flux` replaces that washout with `aerosol_rainout`.

    222Rn: soil source (Jacob et al., 1997), PBL mixing and decay. 210Pb: the decayed 222Rn, PBL mixing, then sulfate's
    settling, dry deposition and wet scavenging, so it tests the removal applied to submicron aerosol.
    """
    assert aero.q_rn222 is not None and aero.q_pb210 is not None
    m_k = torch.clamp(rho_d * dz_c, min=1.0e-5)
    frozen = (t_air_sfc < C.T_FREEZE) if t_air_sfc is not None else torch.zeros_like(surf_type, dtype=torch.bool)
    src_land = aero._rn_src_land * torch.where(frozen, RN222_FROZEN_FACTOR, 1.0)
    src_ocean = aero._rn_src_ocean * (1.0 - torch.clamp(f_seaice, 0.0, 1.0))
    emis = torch.where(
        surf_type == SURF_LAND, src_land, torch.where(surf_type == SURF_OCEAN, src_ocean, torch.zeros_like(src_land))
    ).to(rho_d.dtype)
    exch = _aerosol_pbl_exchange(rho_d, dz_c, u_star_cell, dt)

    q_rn = torch.clamp(aero.q_rn222, min=0.0).clone()
    q_rn[0] = q_rn[0] + dt * emis / m_k[0]
    mix_column_implicit_(q_rn, m_k, exch)
    f_rn = math.exp(-RN222_LAMBDA_S * float(dt))
    q_pb = torch.clamp(aero.q_pb210, min=0.0) + q_rn * (1.0 - f_rn)
    aero.q_rn222 = q_rn * f_rn

    mix_column_implicit_(q_pb, m_k, exch)
    q_pb, dry = _settle_dry_column(q_pb, m_k, rho_d, SO4_V_SETTLE, SO4_V_DRY, dt)
    if rainout_flux is not None:
        r_ph = torch.stack([torch.full_like(q_pb[:1], r) for r in RAINOUT_R_ACC_SOLUBLE], dim=0)
        c_w = torch.stack([torch.full_like(q_pb[0, :1], c) for c in WASHOUT_ACC], dim=0)
        q1, wet1 = aerosol_rainout(q_pb.unsqueeze(0), rho_d, dz_c, rainout_flux, r_ph, c_w, dt)
        q_pb, wet = q1[0], wet1[0] / dt
    else:
        wash = _aerosol_wash_factor(dz_c, precip_rate, SO4_WET_SCAV, dt, precip_flux_k)
        wet = (m_k * q_pb * (1.0 - wash)).sum(dim=0) / dt
        q_pb = q_pb * wash
    if water_flux is not None:
        r = torch.stack([torch.zeros_like(emis), torch.full_like(emis, PLUME_R_SOLUBLE)], dim=0)
        q2, wet2 = aerosol_plume_transport(torch.stack([aero.q_rn222, q_pb], dim=0), rho_d, dz_c, water_flux, r)
        aero.q_rn222, q_pb = q2[0], q2[1]
        wet = wet + wet2[1] / dt
    aero.q_pb210 = q_pb * math.exp(-PB210_LAMBDA_S * float(dt))
    return emis, dry, wet


def _rainout_four_species(
    aero: NaturalAerosolState, rho_d: torch.Tensor, dz_c: torch.Tensor, water_flux: torch.Tensor,
    bc_phil: torch.Tensor | float, dt: float,
) -> torch.Tensor:
    """`aerosol_rainout` of sea salt (coarse), sulfate, BC and OC; returns their wet deposition `[4, N]` per step [kg m^-2].

    BC moves from the insoluble to the soluble share as it ages, as in the plume.
    """
    like = aero.q_ss[0]
    phil = torch.clamp(torch.as_tensor(bc_phil, dtype=like.dtype, device=like.device), 0.0, 1.0) * torch.ones_like(like)
    r_rows: list[torch.Tensor] = []
    for r_sol, r_ins, r_ss in zip(RAINOUT_R_ACC_SOLUBLE, RAINOUT_R_INSOLUBLE, RAINOUT_R_COARSE_SOLUBLE):
        acc = torch.full_like(like, r_sol)
        r_rows.append(torch.stack([torch.full_like(like, r_ss), acc, r_ins + (r_sol - r_ins) * phil, acc], dim=0))
    r_phase = torch.stack(r_rows, dim=0)
    one = torch.ones_like(like[:1])
    c_wash = torch.stack(
        [torch.cat([c_ss * one, c_acc * one, c_acc * one, c_acc * one]) for c_ss, c_acc in zip(WASHOUT_COARSE, WASHOUT_ACC)],
        dim=0,
    )
    q_new, wet = aerosol_rainout(
        torch.stack([aero.q_ss, aero.q_so4, aero.q_bc, aero.q_oc], dim=0), rho_d, dz_c, water_flux, r_phase, c_wash, dt
    )
    aero.q_ss, aero.q_so4, aero.q_bc, aero.q_oc = q_new.unbind(0)
    return wet


def _plume_four_species(
    aero: NaturalAerosolState, rho_d: torch.Tensor, dz_c: torch.Tensor, water_flux: torch.Tensor,
    bc_phil: torch.Tensor | float,
) -> torch.Tensor:
    """Convective plume step of sea salt, sulfate, BC and OC; returns their wet deposition `[4, N]` per step [kg m^-2].

    Sea salt, sulfate and OC take the soluble ratio; BC moves from the insoluble to the soluble ratio as it ages.
    """
    like = aero.q_ss[0]
    phil = torch.clamp(torch.as_tensor(bc_phil, dtype=like.dtype, device=like.device), 0.0, 1.0) * torch.ones_like(like)
    r_bc = PLUME_R_INSOLUBLE + (PLUME_R_SOLUBLE - PLUME_R_INSOLUBLE) * phil
    sol = torch.full_like(like, PLUME_R_SOLUBLE)
    q_new, wet = aerosol_plume_transport(
        torch.stack([aero.q_ss, aero.q_so4, aero.q_bc, aero.q_oc], dim=0), rho_d, dz_c, water_flux,
        torch.stack([sol, sol, r_bc, sol], dim=0),
    )
    aero.q_ss, aero.q_so4, aero.q_bc, aero.q_oc = q_new.unbind(0)
    return wet


def step_natural_aerosols_column(
    aero: NaturalAerosolState,
    rho_d: torch.Tensor,
    dz_c: torch.Tensor,
    surf_type: torch.Tensor,
    sst_k: torch.Tensor,
    u10_ms: torch.Tensor,
    f_seaice: torch.Tensor,
    precip_rate: torch.Tensor,
    dt: float,
    chl_sfc_mg_m3: torch.Tensor | None = None,
    fire_bc_kg_m2s: torch.Tensor | None = None,
    fire_oc_kg_m2s: torch.Tensor | None = None,
    soa_oc_kg_m2s: torch.Tensor | None = None,
    u_star_cell: torch.Tensor | None = None,
    fire_intensity_kw_m: torch.Tensor | None = None,
    rh_3d: torch.Tensor | None = None,
    anthro_so4_kg_m2s: torch.Tensor | None = None,
    anthro_bc_kg_m2s: torch.Tensor | None = None,
    anthro_oc_kg_m2s: torch.Tensor | None = None,
    enable_natural_sources: bool = True,
    temp_3d: torch.Tensor | None = None,
    pres_3d: torch.Tensor | None = None,
    q_dust_3d: torch.Tensor | None = None,
    w_eff: float | torch.Tensor = 0.4,
    dust_budget_kgm2s: torch.Tensor | None = None,
    water_flux: torch.Tensor | None = None,
    precip_flux_k: torch.Tensor | None = None,
    rainout_flux: torch.Tensor | None = None,
) -> None:
    """Advance natural + optional anthropogenic aerosol columns (emission, plume, PBL mixing, settling, washout) & AOD/CCN.

    `dust_budget_kgm2s` `[3, N]` (dust emission, dry and wet deposition of this step) joins the budget accumulators.
    `water_flux` (the host closure's `WATER_FLUX_PLANES`) adds convective transport with in-plume scavenging of the four
    species, 222Rn and 210Pb (`aerosol_plume_transport`); without it they see no convective transport.
    `precip_flux_k` `[Nz, N]` (`precip_flux_profile`) replaces the fixed washout profile of the four species and 210Pb
    with the closure's layer precipitation flux.
    `rainout_flux` (`WATER_FLUX_PLANES`) replaces that washout altogether with separate in-cloud and below-cloud
    scavenging (`aerosol_rainout`).
    """
    if rainout_flux is not None:
        precip_flux_k = torch.zeros_like(rho_d)  # Switches the bulk washout off in the column kernels
    if enable_natural_sources:
        emis_ss, emis_so4 = compute_seasalt_and_dms_emissions(
            surf_type, sst_k, u10_ms, f_seaice, chl_sfc_mg_m3=chl_sfc_mg_m3
        )
    else:
        emis_ss = torch.zeros_like(u10_ms)
        emis_so4 = torch.zeros_like(u10_ms)
    if anthro_so4_kg_m2s is not None:
        emis_so4 = emis_so4 + torch.clamp(anthro_so4_kg_m2s, min=0.0)
    emis_bc_fire = (
        torch.clamp(fire_bc_kg_m2s, min=0.0)
        if (enable_natural_sources and fire_bc_kg_m2s is not None)
        else torch.zeros_like(emis_ss)
    )
    emis_bc = emis_bc_fire + (torch.clamp(anthro_bc_kg_m2s, min=0.0) if anthro_bc_kg_m2s is not None else 0.0)
    emis_oc_fire = (
        torch.clamp(fire_oc_kg_m2s, min=0.0)
        if (enable_natural_sources and fire_oc_kg_m2s is not None)
        else torch.zeros_like(emis_ss)
    )
    if enable_natural_sources and soa_oc_kg_m2s is not None:
        soa_pos = torch.clamp(soa_oc_kg_m2s, min=0.0)
        emis_oc = emis_oc_fire + soa_pos
        aero.emis_soa_kgm2s = soa_pos
    else:
        emis_oc = emis_oc_fire
        aero.emis_soa_kgm2s = torch.zeros_like(emis_ss)
    if anthro_oc_kg_m2s is not None:
        emis_oc = emis_oc + torch.clamp(anthro_oc_kg_m2s, min=0.0)

    plume_top_m = (
        compute_fire_plume_top_m(fire_intensity_kw_m)
        if fire_intensity_kw_m is not None
        else torch.zeros_like(emis_ss)
    )
    fire_oc_frac = torch.where(
        emis_oc > 1.0e-30,
        torch.clamp(emis_oc_fire / torch.clamp(emis_oc, min=1.0e-30), 0.0, 1.0),
        torch.zeros_like(emis_oc),
    )
    fire_bc_frac = torch.where(
        emis_bc > 1.0e-30,
        torch.clamp(emis_bc_fire / torch.clamp(emis_bc, min=1.0e-30), 0.0, 1.0),
        torch.zeros_like(emis_bc),
    )

    if getattr(aero, "f_bc_phil", None) is None:
        aero.f_bc_phil = torch.zeros_like(aero.q_bc)
    assert aero.f_bc_phil is not None
    q_bc_pre = torch.clamp(aero.q_bc, min=0.0)
    mass_c_pre = torch.clamp(rho_d * dz_c, min=0.0)
    use_fused_bc_arg00 = (
        can_use_elem_metal(rho_d)
        and can_use_elem_metal(q_bc_pre)
        and rho_d.ndim == 2
        and get_active_gpu_backend(aero.q_ss.device) in ("mps", "cuda")
        and not aero.q_ss.requires_grad
    )
    u_st = (
        torch.clamp(u_star_cell, min=0.05)
        if u_star_cell is not None
        else torch.clamp(0.035 * torch.clamp(u10_ms, min=0.0), min=0.05)
    )

    # Effective BC wet-scavenging weighted by mass-mean aged hydrophilic fraction (Bond et al., 2013)
    bc_w_col = torch.clamp((mass_c_pre * q_bc_pre).sum(dim=0), min=0.0)
    bc_phil_mean = torch.where(
        bc_w_col > 1.0e-20,
        (mass_c_pre * q_bc_pre * torch.clamp(aero.f_bc_phil, 0.0, 1.0)).sum(dim=0) / torch.clamp(bc_w_col, min=1.0e-20),
        torch.zeros_like(bc_w_col),
    )

    q_pre_4 = torch.clamp(torch.stack([aero.q_ss, aero.q_so4, aero.q_bc, aero.q_oc], dim=0), min=0.0)
    emis_4 = torch.stack([emis_ss, emis_so4, emis_bc, emis_oc], dim=0)
    if get_active_gpu_backend(aero.q_ss.device) in ("mps", "cuda"):
        q_in = torch.stack([aero.q_ss, aero.q_so4, aero.q_bc, aero.q_oc], dim=0)
        q_out, aod_out = dispatch_natural_aerosol_4sp_metal(
            q_in=q_in,
            rho_d=rho_d,
            dz_c=dz_c,
            emis_4=emis_4,
            precip_rate=precip_rate,
            u_star_cell=u_st,
            v_settle_4=(SEASALT_V_SETTLE, SO4_V_SETTLE, BC_V_SETTLE, BC_V_SETTLE),
            v_dry_4=(SEASALT_V_DRY, SO4_V_DRY, BC_V_DRY, BC_V_DRY),
            alpha_wet_4=(SEASALT_WET_SCAV, SO4_WET_SCAV, BC_WET_SCAV, OC_WET_SCAV),
            mee_4=(MEE_SS_550, MEE_SO4_550, MEE_BC_550, MEE_OC_550),
            dt=float(dt),
            plume_top_m=plume_top_m,
            fire_oc_frac=torch.stack([fire_bc_frac, fire_oc_frac, bc_phil_mean], dim=0),
            rh_3d=rh_3d,
            hygro_gamma_4=(HYGRO_GAMMA_SS, HYGRO_GAMMA_SO4, HYGRO_GAMMA_BC, HYGRO_GAMMA_OC),
            hygro_max_4=(HYGRO_MAX_SS, HYGRO_MAX_SO4, HYGRO_MAX_BC, HYGRO_MAX_OC),
            precip_flux_k=precip_flux_k,
        )
        aero.q_ss, aero.q_so4, aero.q_bc, aero.q_oc = q_out[0], q_out[1], q_out[2], q_out[3]
        aero.aod_ss, aero.aod_so4, aero.aod_bc, aero.aod_oc = aod_out[0], aod_out[1], aod_out[2], aod_out[3]
    else:
        bc_wet_eff = BC_WET_SCAV * (0.35 + 1.30 * torch.clamp(bc_phil_mean, 0.0, 1.0))
        aero.q_ss = _step_single_aerosol_column(
            aero.q_ss, rho_d, dz_c, emis_ss, precip_rate, u_st, SEASALT_V_SETTLE, SEASALT_V_DRY, SEASALT_WET_SCAV, dt,
            precip_flux_k=precip_flux_k,
        )
        aero.q_so4 = _step_single_aerosol_column(
            aero.q_so4, rho_d, dz_c, emis_so4, precip_rate, u_st, SO4_V_SETTLE, SO4_V_DRY, SO4_WET_SCAV, dt,
            precip_flux_k=precip_flux_k,
        )
        aero.q_bc = _step_single_aerosol_column(
            aero.q_bc, rho_d, dz_c, emis_bc, precip_rate * (bc_wet_eff / max(BC_WET_SCAV, 1.0e-6)),
            u_st, BC_V_SETTLE, BC_V_DRY, BC_WET_SCAV, dt,
            plume_top_m=plume_top_m,
            fire_frac=fire_bc_frac,
            precip_flux_k=(precip_flux_k * (bc_wet_eff / max(BC_WET_SCAV, 1.0e-6)) if precip_flux_k is not None else None),
        )
        aero.q_oc = _step_single_aerosol_column(
            aero.q_oc, rho_d, dz_c, emis_oc, precip_rate, u_st, BC_V_SETTLE, BC_V_DRY, OC_WET_SCAV, dt,
            plume_top_m=plume_top_m,
            fire_frac=fire_oc_frac,
            precip_flux_k=precip_flux_k,
        )
        # Diagnose 550 nm RH-dependent column AOD [-]
        mass_c = rho_d * dz_c
        if rh_3d is not None:
            f_ss, f_so4, _, f_oc = compute_hygroscopic_growth(rh_3d)
            aero.aod_ss = MEE_SS_550 * (mass_c * aero.q_ss * f_ss).sum(dim=0)
            aero.aod_so4 = MEE_SO4_550 * (mass_c * aero.q_so4 * f_so4).sum(dim=0)
            aero.aod_bc = MEE_BC_550 * (mass_c * aero.q_bc).sum(dim=0)
            aero.aod_oc = MEE_OC_550 * (mass_c * aero.q_oc * f_oc).sum(dim=0)
        else:
            aero.aod_ss = MEE_SS_550 * (mass_c * aero.q_ss).sum(dim=0)
            aero.aod_so4 = MEE_SO4_550 * (mass_c * aero.q_so4).sum(dim=0)
            aero.aod_bc = MEE_BC_550 * (mass_c * aero.q_bc).sum(dim=0)
            aero.aod_oc = MEE_OC_550 * (mass_c * aero.q_oc).sum(dim=0)

    # Budget: emission, dry and wet deposition of the four species (and dust, 222Rn, 210Pb), integrated over time
    if aero.budget_acc is not None and aero.budget_acc_s is not None:
        q_post_4 = torch.stack([aero.q_ss, aero.q_so4, aero.q_bc, aero.q_oc], dim=0)
        m_b = torch.clamp(rho_d * dz_c, min=1.0e-5)
        alpha_4 = (
            SEASALT_WET_SCAV, SO4_WET_SCAV, BC_WET_SCAV * (0.35 + 1.30 * torch.clamp(bc_phil_mean, 0.0, 1.0)), OC_WET_SCAV
        )
        v_bot_4 = (SEASALT_V_SETTLE + SEASALT_V_DRY, SO4_V_SETTLE + SO4_V_DRY, BC_V_SETTLE + BC_V_DRY, BC_V_SETTLE + BC_V_DRY)
        dry_l: list[torch.Tensor] = []
        wet_l: list[torch.Tensor] = []
        for i_sp in range(4):
            wash_0 = _aerosol_wash_factor(
                dz_c[:1], precip_rate, alpha_4[i_sp], dt, precip_flux_k[:1] if precip_flux_k is not None else None
            )[0]
            d_i, w_i = _aerosol_deposition(
                q_pre_4[i_sp], q_post_4[i_sp], m_b, rho_d[0], wash_0, v_bot_4[i_sp], emis_4[i_sp], dt
            )
            dry_l.append(d_i)
            wet_l.append(w_i)
        if rainout_flux is not None:
            wet_r = _rainout_four_species(aero, rho_d, dz_c, rainout_flux, bc_phil_mean, float(dt)) / float(dt)
            wet_l = [w + wr for w, wr in zip(wet_l, wet_r.unbind(0))]
        if water_flux is not None:
            wet_p = _plume_four_species(aero, rho_d, dz_c, water_flux, bc_phil_mean) / float(dt)
            wet_l = [w + wp for w, wp in zip(wet_l, wet_p.unbind(0))]
        z_b = torch.zeros_like(emis_ss)
        du_b = list(dust_budget_kgm2s.unbind(0)) if dust_budget_kgm2s is not None else [z_b, z_b, z_b]
        rn_b = [z_b, z_b, z_b]
        if aero.q_rn222 is not None and aero.q_pb210 is not None:
            rn_b = list(step_radionuclides_column(
                aero, rho_d, dz_c, surf_type, f_seaice, temp_3d[0] if temp_3d is not None else None,
                precip_rate, u_st, dt, water_flux=water_flux, precip_flux_k=precip_flux_k, rainout_flux=rainout_flux,
            ))
        rows = [torch.clamp(e, min=0.0) for e in emis_4.unbind(0)] + dry_l + wet_l + du_b + rn_b
        aero.budget_acc = aero.budget_acc + float(dt) * torch.stack(rows, dim=0).to(aero.budget_acc.dtype)
        aero.budget_acc_s = aero.budget_acc_s + float(dt)
    else:
        if rainout_flux is not None:
            _rainout_four_species(aero, rho_d, dz_c, rainout_flux, bc_phil_mean, float(dt))
        if water_flux is not None:
            _plume_four_species(aero, rho_d, dz_c, water_flux, bc_phil_mean)
        if aero.q_rn222 is not None and aero.q_pb210 is not None:
            step_radionuclides_column(
                aero, rho_d, dz_c, surf_type, f_seaice, temp_3d[0] if temp_3d is not None else None, precip_rate, u_st,
                dt, water_flux=water_flux, precip_flux_k=precip_flux_k, rainout_flux=rainout_flux,
            )

    # Prognostic hydrophobic -> hydrophilic BC aging (tau ~ 1.5 d), BC deposition, & ARG00 CCN activation
    import math as _math

    alpha_age_bc = float(-_math.expm1(-min(max(float(dt) / BC_AGE_TAU_S, 0.0), 20.0)))
    aero.emis_ss_kgm2s = emis_ss
    aero.emis_so4_kgm2s = emis_so4

    if use_fused_bc_arg00:
        f_phil_out, ccn_3d_eff, ccn_0_eff, inp_bc_out, dep_bc_out = dispatch_aerosol_bc_aging_arg00_ccn_metal(
            rho_d=rho_d,
            dz_c=dz_c,
            q_ss=aero.q_ss,
            q_so4=aero.q_so4,
            q_bc=aero.q_bc,
            q_oc=aero.q_oc,
            q_bc_pre=q_bc_pre,
            f_bc_phil=aero.f_bc_phil,
            emis_bc=emis_bc,
            emis_bc_fire=emis_bc_fire,
            plume_top_m=plume_top_m,
            dt=float(dt),
            alpha_age_bc=alpha_age_bc,
            bc_fire_phil_init=float(BC_FIRE_PHIL_INIT),
            bc_anthro_phil_init=float(BC_ANTHRO_PHIL_INIT),
            q_dust_3d=q_dust_3d,
            temp_3d=temp_3d,
            pres_3d=pres_3d,
            w_eff=w_eff,
        )
        aero.f_bc_phil = f_phil_out
        aero.dep_bc_kgm2s = dep_bc_out
        aero.ccn_aero_3d_m3 = ccn_3d_eff
        aero.ccn_aero_m3 = ccn_0_eff
        aero.inp_bc_3d = inp_bc_out
        return

    nz_a = int(rho_d.shape[0])
    z_top_l = torch.cumsum(dz_c, dim=0)
    z_bot_l = z_top_l - dz_c
    z_rel = z_top_l - 0.5 * dz_c
    if z_rel.ndim == 1:
        z_rel = z_rel.unsqueeze(1)

    emis_bc_anthro = torch.clamp(emis_bc - emis_bc_fire, min=0.0)
    fire_loft = torch.where(plume_top_m > 0.0, emis_bc_fire, torch.zeros_like(emis_bc_fire))
    emis_bc_grd = emis_bc_anthro + (emis_bc_fire - fire_loft)
    dq_bc_grd_0 = (float(dt) * emis_bc_grd) / torch.clamp(mass_c_pre[0], min=1.0e-5)
    f_grd_src = torch.where(
        emis_bc_grd > 1.0e-30,
        (BC_FIRE_PHIL_INIT * (emis_bc_fire - fire_loft) + BC_ANTHRO_PHIL_INIT * emis_bc_anthro)
        / torch.clamp(emis_bc_grd, min=1.0e-30),
        torch.zeros_like(emis_bc_grd),
    )
    zp_l = torch.where(plume_top_m > 0.0, plume_top_m, torch.zeros_like(plume_top_m)).unsqueeze(0)
    dz_ov_l = torch.clamp(torch.minimum(z_top_l, zp_l) - z_bot_l, min=0.0)
    z_cov_l = torch.clamp(dz_ov_l.sum(dim=0, keepdim=True), min=1.0)
    dq_bc_plume = torch.where(
        (zp_l > 0.0) & (dz_ov_l > 0.0),
        (float(dt) * fire_loft.unsqueeze(0) * (dz_ov_l / z_cov_l)) / torch.clamp(mass_c_pre, min=1.0e-5),
        torch.zeros_like(q_bc_pre),
    )
    q_bc_tot_src = q_bc_pre + dq_bc_plume
    q_bc_tot_src[0] = q_bc_tot_src[0] + dq_bc_grd_0
    f_phil_num = q_bc_pre * torch.clamp(aero.f_bc_phil, 0.0, 1.0) + dq_bc_plume * BC_FIRE_PHIL_INIT
    f_phil_num[0] = f_phil_num[0] + dq_bc_grd_0 * f_grd_src
    f_bc_dil = torch.where(
        q_bc_tot_src > 1.0e-20,
        f_phil_num / torch.clamp(q_bc_tot_src, min=1.0e-20),
        torch.zeros_like(q_bc_pre),
    )
    aero.f_bc_phil = torch.clamp(f_bc_dil + alpha_age_bc * (1.0 - f_bc_dil), 0.0, 1.0)

    # Exact column-conserved BC wet+dry deposition flux [kg BC m^-2 s^-1] for snow/sea-ice darkening
    # Summed per layer: the difference of two column sums loses the flux to float32 round-off
    bc_loss = (mass_c_pre * (q_bc_pre - torch.clamp(aero.q_bc, min=0.0))).sum(dim=0)
    aero.dep_bc_kgm2s = torch.clamp((bc_loss + float(dt) * emis_bc) / max(float(dt), 1.0), min=0.0)

    # Convert 3D aerosol mass concentrations -> ARG00 activated CCN [m^-3] and BC INP enhancement [-].
    # Restrict multimodal ARG00 vapor-competition evaluation to z_bot < 22 km (above 22 km, T < 235 K /
    # p < 40 hPa prohibits liquid cloud droplets, cutting 5-mode 3D CCN DRAM & compute by >2.2x on 90 km grids).
    _ccn_key = (nz_a, int(dz_c.data_ptr()), tuple(dz_c.shape))
    _ccn_hit = getattr(aero, "_k_ccn_top_cache", None)
    if _ccn_hit is not None and _ccn_hit[0] == _ccn_key:
        k_ccn_top = int(_ccn_hit[1])
    else:
        z_bot_min_k = z_bot_l.amin(dim=1) if z_bot_l.ndim == 2 else z_bot_l
        k_ccn_top = int((z_bot_min_k < 22000.0).sum().item())
        k_ccn_top = min(max(k_ccn_top, 1), nz_a)
        setattr(aero, "_k_ccn_top_cache", (_ccn_key, k_ccn_top))

    if k_ccn_top < nz_a:
        sl_c = slice(0, k_ccn_top)
        w_eff_sl = w_eff[sl_c] if (isinstance(w_eff, torch.Tensor) and w_eff.ndim == 2) else w_eff
        ccn_lo = compute_arg00_ccn_m3(
            rho_d=rho_d[sl_c],
            q_ss=aero.q_ss[sl_c],
            q_so4=aero.q_so4[sl_c],
            q_bc=aero.q_bc[sl_c],
            q_oc=aero.q_oc[sl_c],
            f_bc_phil=aero.f_bc_phil[sl_c],
            q_dust=(q_dust_3d[sl_c] if q_dust_3d is not None else None),
            temp_3d=(temp_3d[sl_c] if temp_3d is not None else None),
            pres_3d=(pres_3d[sl_c] if pres_3d is not None else None),
            w_eff=w_eff_sl,
        )
        z_rel_lo = z_rel[sl_c]
        pbl_w = (z_rel_lo <= 1200.0).to(ccn_lo.dtype)
        ccn_pbl = (ccn_lo * pbl_w).sum(dim=0, keepdim=True) / torch.clamp(pbl_w.sum(dim=0, keepdim=True), min=1.0)
        ccn_loft = ccn_pbl * torch.exp(-torch.clamp(z_rel / 6500.0, min=0.0, max=20.0))
        ccn_3d_eff = torch.empty_like(rho_d)
        ccn_3d_eff[sl_c] = torch.clamp(torch.maximum(ccn_lo, ccn_loft[sl_c]) + 6.0e6, min=1.2e7, max=5.0e9)
        ccn_3d_eff[k_ccn_top:] = torch.clamp(ccn_loft[k_ccn_top:] + 6.0e6, min=1.2e7, max=5.0e9)
    else:
        ccn_3d = compute_arg00_ccn_m3(
            rho_d=rho_d,
            q_ss=aero.q_ss,
            q_so4=aero.q_so4,
            q_bc=aero.q_bc,
            q_oc=aero.q_oc,
            f_bc_phil=aero.f_bc_phil,
            q_dust=q_dust_3d,
            temp_3d=temp_3d,
            pres_3d=pres_3d,
            w_eff=w_eff,
        )
        pbl_w = (z_rel <= 1200.0).to(ccn_3d.dtype)
        ccn_pbl = (ccn_3d * pbl_w).sum(dim=0, keepdim=True) / torch.clamp(pbl_w.sum(dim=0, keepdim=True), min=1.0)
        ccn_loft = ccn_pbl * torch.exp(-torch.clamp(z_rel / 6500.0, min=0.0, max=20.0))
        ccn_3d_eff = torch.clamp(torch.maximum(ccn_3d, ccn_loft) + 6.0e6, min=1.2e7, max=5.0e9)
    aero.ccn_aero_3d_m3 = ccn_3d_eff
    aero.ccn_aero_m3 = ccn_3d_eff[0]
    aero.inp_bc_3d = torch.clamp(aero.q_bc * 5.0e8, min=0.0, max=2.0)
