#!/usr/bin/env python3
"""Write the ERA5-nudged tracer-evaluation configs from the upstream base TOMLs.

    python config/tracer_eval/make_configs.py

Only the boundary conditions, nudging, dates and output differ from upstream: no physics parameter is changed.
Edit this script, not the generated files.
"""
from __future__ import annotations

import json
from pathlib import Path
import re

REPO = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
G6_BASE = REPO / "config" / "aoba_default.toml"
G4_BASE = REPO / "config" / "presets" / "earth_g4z64_g7z64_all_esm_spinup.toml"
ERA5 = "/mnt/ssd/era5_arco_1p5"

# Historical boundary conditions of config/presets/cmip7_deck_amip.toml + large-scale ERA5 nudging
AMIP_NUDGED = {("forcing", k): v for k, v in {
    "co2_mode": "scenario", "ghg_mode": "scenario", "ghg_scenario": "historical",
    "solar_constant": 1361.0, "enable_solar_cycle": True, "solar_mode": "cmip7_historical",
    "calendar_type": "gregorian",
    "ocean_mode": "prescribed_sst", "ocean_glevel": 0, "ocean_stride": 4,
    "enable_seaice_drift": False, "enable_ocean_bgc": False, "enable_seaice_evp_itd": False,
    "anthro_aerosol_scenario": "historical", "volcanic_mode": "cmip7_historical", "lulcc_scenario": "historical",
    "cmip_experiment_id": "amip", "cmip_parent_experiment_id": "no parent",
    "enable_era5_nudging": True, "nudging_data_dir": ERA5, "nudging_tau_hours": 1.0,
    "nudging_scale_km": 1000.0, "nudging_vars": "u,v,t",
}.items()}
OUTPUT = {("output", k): v for k, v in {
    "snapshots_enabled": False, "highfreq_enabled": False, "cmip7_output_enabled": False,
}.items()}


def period(start: str, end: str, years: int, sst: str) -> dict:
    """`end` is the first day that is not simulated; `years` only has to cover the period."""
    return {("forcing", "start_date"): start, ("forcing", "amip_sst_path"): f"{ERA5}/{sst}",
            ("output", "end_date"): end, ("output", "years"): years}


# Evaluation-only tracers of the G6 runs
TRACERS = {("forcing", "enable_radionuclide_tracers"): True}
CONVTR = {("forcing", "enable_aerosol_convective_transport"): True}
FLUXWASH = {("forcing", "enable_aerosol_flux_washout"): True}
RAINOUT = {("forcing", "enable_aerosol_rainout"): True}

SST_2010 = "era5_sst_sic_200611-201012.npz"
SST_1990 = "era5_sst_sic_1985-1991.npz"
# Monthly means follow calendar months only when a run starts on 1 January (otherwise they are 1/12-year windows),
# so each experiment is a two-month spin-up run and a calendar-year run started from its final restart.
TARGETS = {
    # Common initial state: three years at G4, then remapped to G6
    "g4_init_200611-200910.toml": (G4_BASE, period("2006-11-01", "2009-11-01", 4, SST_2010)),
    # Base experiment: two months of spin-up, then the year 2010
    "g6_spinup_200911-200912.toml": (G6_BASE, {**period("2009-11-01", "2010-01-01", 1, SST_2010), **TRACERS}),
    "g6_2010.toml": (G6_BASE, {**period("2010-01-01", "2011-01-01", 1, SST_2010), **TRACERS}),
    # Stage 3 candidate: aerosols, 222Rn and 210Pb ride the closure's convective plume
    "g6_spinup_200911-200912_convtr.toml": (G6_BASE, {**period("2009-11-01", "2010-01-01", 1, SST_2010), **TRACERS, **CONVTR}),
    "g6_2010_convtr.toml": (G6_BASE, {**period("2010-01-01", "2011-01-01", 1, SST_2010), **TRACERS, **CONVTR}),
    # ... plus washout by the closure's layer precipitation flux
    "g6_spinup_200911-200912_fluxwash.toml": (
        G6_BASE, {**period("2009-11-01", "2010-01-01", 1, SST_2010), **TRACERS, **CONVTR, **FLUXWASH}),
    "g6_2010_fluxwash.toml": (G6_BASE, {**period("2010-01-01", "2011-01-01", 1, SST_2010), **TRACERS, **CONVTR, **FLUXWASH}),
    # ... or the plume plus separate in-cloud and below-cloud scavenging
    "g6_spinup_200911-200912_rainout.toml": (
        G6_BASE, {**period("2009-11-01", "2010-01-01", 1, SST_2010), **TRACERS, **CONVTR, **RAINOUT}),
    "g6_2010_rainout.toml": (G6_BASE, {**period("2010-01-01", "2011-01-01", 1, SST_2010), **TRACERS, **CONVTR, **RAINOUT}),
    # Independent year for the final check of a candidate (GNIP monthly data)
    "g6_spinup_198911-198912.toml": (G6_BASE, {**period("1989-11-01", "1990-01-01", 1, SST_1990), **TRACERS}),
    "g6_1990.toml": (G6_BASE, {**period("1990-01-01", "1991-01-01", 1, SST_1990), **TRACERS}),
    "g6_spinup_198911-198912_fluxwash.toml": (
        G6_BASE, {**period("1989-11-01", "1990-01-01", 1, SST_1990), **TRACERS, **CONVTR, **FLUXWASH}),
    "g6_1990_fluxwash.toml": (G6_BASE, {**period("1990-01-01", "1991-01-01", 1, SST_1990), **TRACERS, **CONVTR, **FLUXWASH}),
    "g6_spinup_198911-198912_rainout.toml": (
        G6_BASE, {**period("1989-11-01", "1990-01-01", 1, SST_1990), **TRACERS, **CONVTR, **RAINOUT}),
    "g6_1990_rainout.toml": (G6_BASE, {**period("1990-01-01", "1991-01-01", 1, SST_1990), **TRACERS, **CONVTR, **RAINOUT}),
}


def fmt(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    return json.dumps(v) if isinstance(v, str) else repr(v)


def apply(text: str, overrides: dict) -> str:
    lines, todo, section, last = text.splitlines(keepends=True), dict(overrides), None, {}
    for i, line in enumerate(lines):
        if m := re.match(r"^\[([^\]]+)\]\s*$", line):
            section = m.group(1)
        elif (m := re.match(r"^([A-Za-z0-9_]+)\s*=", line)) and section is not None:
            last[section] = i
            if (section, m.group(1)) in todo:
                lines[i] = f"{m.group(1)} = {fmt(todo.pop((section, m.group(1))))}\n"
    for (sec, k), v in sorted(todo.items(), key=lambda kv: -last[kv[0][0]]):  # keys the base lacks
        lines.insert(last[sec] + 1, f"{k} = {fmt(v)}\n")
    return "".join(lines)


def main() -> None:
    for name, (base, per) in TARGETS.items():
        head = f"# Generated by config/tracer_eval/make_configs.py from {base.relative_to(REPO)}; edit the script.\n"
        (OUT / name).write_text(head + apply(base.read_text(), {**AMIP_NUDGED, **OUTPUT, **per}))
        print("wrote", name)


if __name__ == "__main__":
    main()
