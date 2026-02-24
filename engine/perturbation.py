"""
perturbation.py — Operational State Perturbation Engine
Generates a coherent operational context for each scenario by sampling
values across all perturbation axes defined in the AOSML file.
Values are realistic and correlated — e.g. high fatigue is more likely
when sectors_completed is high and time_of_day is late afternoon.
"""

import random
import math
from dataclasses import dataclass, field
from typing import Optional


# ─── Season / month helpers ──────────────────────────────────────────────────

WET_MONTHS  = [11, 12, 1, 2, 3, 4]
DRY_MONTHS  = [5, 6, 7, 8, 9, 10]
PEAK_MONTHS = [6, 7, 8, 9, 10]      # high tourist season


def random_month() -> int:
    # Weight toward peak season (higher operational tempo)
    return random.choices(
        list(range(1, 13)),
        weights=[4, 4, 5, 5, 5, 8, 10, 10, 10, 9, 8, 6],
        k=1
    )[0]


def is_wet_season(month: int) -> bool:
    return month in WET_MONTHS


def is_peak_season(month: int) -> bool:
    return month in PEAK_MONTHS


# ─── Perturbation state dataclass ────────────────────────────────────────────

@dataclass
class OperationalState:
    """
    A fully-specified snapshot of operational conditions for one scenario.
    Every field directly maps to one or more AOSML perturbation_axis variables.
    """

    # ── Temporal context
    month: int = 7
    hour_of_day: int = 10             # 0-23 local time
    is_wet_season: bool = False
    is_peak_season: bool = True

    # ── Fatigue axis
    fdp_elapsed_h: float = 4.0        # hours into flight duty period
    sectors_completed: int = 2         # sectors flown before this one
    rest_before_duty_h: float = 10.0  # hours of rest before FDP start
    early_start: bool = False          # 0500-0700 departure
    fatigue_score: float = 0.0        # 0.0 (alert) → 1.0 (severely fatigued)

    # ── Weather axis
    visibility_m: int = 8000
    thunderstorm_present: bool = False
    thunderstorm_proximity_nm: Optional[float] = None
    crosswind_kts: float = 5.0
    density_altitude_ft: int = 3500
    surface_wind_kts: float = 8.0
    rain_on_strip: bool = False
    dust_haze: bool = False

    # ── Aircraft technical axis
    aircraft_id: str = "AC_C208"
    aircraft_type: str = "C208"
    engine_health: float = 0.95        # 1.0 = perfect, 0.0 = failed
    avionics_serviceable: bool = True
    deferred_defects: int = 0          # number of open deferred defects
    mel_item_active: bool = False
    time_since_last_maintenance_h: float = 50.0
    gpws_fitted: bool = False

    # ── Weight and balance axis
    pax_count: int = 4
    declared_pax_weight_kg: float = 320.0
    actual_pax_weight_kg: float = 352.0   # systematic under-declaration
    cargo_weight_kg: float = 50.0
    fuel_on_board_kg: float = 400.0
    wb_within_limits: bool = True
    weight_exceedance_kg: float = 0.0
    cg_position: str = "normal"            # normal / fwd_limit / aft_limit / exceeded

    # ── Strip condition axis
    aerodrome_id: str = "ADROME_SAVUTI"
    strip_type: str = "bush_strip"
    strip_length_usable_m: int = 700
    strip_surface: str = "grass_sand"
    wildlife_on_strip: bool = False
    strip_wet: bool = False
    strip_soft: bool = False
    lighting_available: bool = False
    atc_available: bool = False
    fuel_at_destination: bool = False

    # ── Interface quality axis
    lodge_brief_accurate: bool = True
    lodge_brief_received: bool = True
    dispatch_info_complete: bool = True
    atc_coverage_available: bool = True
    vhf_coverage: bool = True
    manifest_weight_error_kg: float = 0.0

    # ── Crew experience axis
    pilot_hours_on_type: int = 800
    strip_familiarity: str = "familiar"    # familiar / limited / unfamiliar
    recency_days: int = 15
    crm_quality: str = "adequate"          # good / adequate / poor
    single_pilot_ops: bool = True

    # ── Organisational pressure axis
    schedule_pressure: float = 0.3         # 0.0 = none, 1.0 = extreme
    commercial_pressure_from_lodge: float = 0.2
    chief_pilot_available: bool = True
    chief_pilot_airborne: bool = False
    aircraft_airborne_simultaneously: int = 2

    # ── Maintenance state axis
    latent_defect_present: bool = False
    aog_scenario: bool = False
    deferred_defect_known_to_crew: bool = True
    time_since_inspection_h: float = 80.0
    between_sector_inspection_done: bool = True

    # ── Derived composite risk flags (computed post-init)
    last_light_risk: bool = False
    interface_compression_active: bool = False
    single_engine_at_risk: bool = False
    performance_margin_pct: float = 30.0   # % margin on takeoff performance


# ─── Perturbation sampler ─────────────────────────────────────────────────────

class PerturbationEngine:
    """
    Generates coherent OperationalState instances by sampling perturbation
    axes with realistic correlations and bush-charter-specific weightings.
    Aircraft and aerodrome weights are derived from the loaded AOSML system.
    """

    def __init__(self, system):
        self.system = system
        self._scenario_counter = 0
        # Derive weights from loaded system so any AOSML file works
        self._aircraft_weights = {
            ac_id: ac.get("count", 1) for ac_id, ac in system.fleet.items()
        }
        self._strip_weights = {
            ad_id: 1 for ad_id in system.aerodromes
        }

    def sample(self) -> OperationalState:
        """Generate one coherent OperationalState."""
        self._scenario_counter += 1
        s = OperationalState()

        # ── Temporal ────────────────────────────────────────────────────────
        s.month         = random_month()
        s.is_wet_season  = is_wet_season(s.month)
        s.is_peak_season = is_peak_season(s.month)
        # Favour early morning / late afternoon departures (operational reality)
        hour_weights = [1,1,1,1,1,3,5,7,6,5,5,4,4,5,6,6,5,4,3,2,1,1,1,1]
        s.hour_of_day = random.choices(range(24), weights=hour_weights, k=1)[0]
        s.early_start = s.hour_of_day in range(5, 8)

        # ── Aircraft ─────────────────────────────────────────────────────────
        ac_ids   = list(self._aircraft_weights.keys())
        ac_wts   = [self._aircraft_weights[a] for a in ac_ids]
        s.aircraft_id   = random.choices(ac_ids, weights=ac_wts, k=1)[0]
        ac_data         = self.system.fleet[s.aircraft_id]
        s.aircraft_type = ac_data["icao_designator"]
        # GPWS / single-pilot: use AOSML if set, else Skylink-style defaults (PC12 has GPWS)
        s.gpws_fitted   = ac_data.get("gpws_fitted") if "gpws_fitted" in ac_data else (s.aircraft_id == "AC_PC12")
        s.single_pilot_ops = ac_data.get("single_pilot_ops") if "single_pilot_ops" in ac_data else (s.aircraft_id != "AC_PC12" or random.random() < 0.3)

        # ── Strip / aerodrome ─────────────────────────────────────────────
        strip_ids = list(self._strip_weights.keys())
        strip_wts = [self._strip_weights[k] for k in strip_ids]
        s.aerodrome_id = random.choices(strip_ids, weights=strip_wts, k=1)[0]
        adrome = self.system.aerodromes.get(s.aerodrome_id, {})
        s.strip_type    = adrome.get("type", "bush_strip")
        s.atc_available = adrome.get("atc_service", "none") != "none"
        s.fuel_at_destination = adrome.get("fuel_availability", "none") != "none"
        s.lighting_available  = s.strip_type in ("international_aerodrome", "domestic_aerodrome")

        # Strip length — sample from range if given
        rwy = (adrome.get("runways") or [{}])[0]
        if "length_m_range" in rwy:
            L = rwy["length_m_range"]
            if len(L) >= 2:
                lo, hi = int(L[0]), int(L[1])
            else:
                lo = hi = int(L[0]) if L else 500
            s.strip_length_usable_m = random.randint(lo, hi)
        elif "length_m" in rwy:
            # Reduce usable length probabilistically (wet/soft/wildlife)
            base = rwy["length_m"]
            s.strip_length_usable_m = int(base * random.uniform(0.70, 1.00))
        s.strip_surface = rwy.get("surface", "grass_sand")

        # ── Weather ───────────────────────────────────────────────────────
        if s.is_wet_season:
            s.thunderstorm_present = random.random() < 0.55
            s.rain_on_strip        = random.random() < 0.40
            s.visibility_m         = random.choices(
                [1000, 2000, 3000, 5000, 8000, 10000],
                weights=[5, 10, 15, 20, 30, 20], k=1)[0]
        else:
            s.thunderstorm_present = random.random() < 0.10
            s.rain_on_strip        = random.random() < 0.05
            s.dust_haze            = random.random() < 0.30
            s.visibility_m         = random.choices(
                [3000, 5000, 8000, 10000, 15000],
                weights=[10, 15, 30, 30, 15], k=1)[0]

        if s.thunderstorm_present:
            s.thunderstorm_proximity_nm = random.uniform(5, 50)

        s.crosswind_kts    = random.choices(
            [0, 3, 6, 9, 12, 15, 18, 20],
            weights=[10, 20, 25, 20, 12, 7, 4, 2], k=1)[0]
        s.surface_wind_kts = s.crosswind_kts + random.uniform(0, 8)

        # Density altitude — Maun 3078ft, summer temps peak
        base_elev = adrome.get("elevation_ft", 3100)
        if s.month in [10, 11, 12, 1, 2, 3]:   # hot months
            temp_offset_ft = random.randint(1800, 3200)
        else:
            temp_offset_ft = random.randint(800, 1800)
        s.density_altitude_ft = base_elev + temp_offset_ft

        # Strip conditions derived from weather
        s.strip_wet  = s.rain_on_strip or (s.is_wet_season and random.random() < 0.25)
        s.strip_soft = s.strip_wet and s.strip_surface in ("grass_sand", "grass", "sand_grass")

        # ── Wildlife ──────────────────────────────────────────────────────
        is_remote = s.strip_type not in ("international_aerodrome", "domestic_aerodrome")
        wildlife_base_prob = 0.35 if (is_remote and s.is_peak_season) else 0.15
        wildlife_base_prob *= (1.5 if not s.lodge_brief_received else 1.0)
        s.wildlife_on_strip = random.random() < wildlife_base_prob

        # ── Fatigue axis ─────────────────────────────────────────────────
        # Peak season: more sectors, earlier starts, longer FDPs
        if s.is_peak_season:
            s.sectors_completed = random.choices(
                [0, 1, 2, 3, 4, 5, 6],
                weights=[5, 10, 20, 25, 20, 12, 8], k=1)[0]
        else:
            s.sectors_completed = random.choices(
                [0, 1, 2, 3, 4, 5, 6],
                weights=[10, 20, 25, 20, 15, 7, 3], k=1)[0]

        s.fdp_elapsed_h     = s.sectors_completed * 1.2 + random.uniform(0.5, 2.0)
        s.rest_before_duty_h = random.choices(
            [8, 9, 10, 11, 12, 13],
            weights=[8, 12, 25, 25, 20, 10], k=1)[0]

        # Fatigue score — composite
        fdp_factor     = min(s.fdp_elapsed_h / 10.0, 1.0)
        sector_factor  = min(s.sectors_completed / 6.0, 1.0)
        rest_factor    = max(0, (10.0 - s.rest_before_duty_h) / 10.0)
        hour_factor    = 0.6 if s.hour_of_day in range(13, 16) else \
                         0.5 if s.hour_of_day in range(5, 7) else \
                         0.3 if s.hour_of_day in range(0, 5) else 0.1
        s.fatigue_score = min(
            0.4 * fdp_factor + 0.3 * sector_factor +
            0.2 * rest_factor + 0.1 * hour_factor, 1.0
        )

        # ── W&B axis ─────────────────────────────────────────────────────
        ac_max_pax = ac_data.get("max_pax", 5)
        s.pax_count = random.randint(1, ac_max_pax)
        # Systematic under-declaration: 4-8 kg per person on average
        weight_error_per_pax = random.gauss(6.0, 3.0)
        s.declared_pax_weight_kg = s.pax_count * random.uniform(75, 88)
        s.actual_pax_weight_kg   = s.declared_pax_weight_kg + (weight_error_per_pax * s.pax_count)
        s.cargo_weight_kg        = random.uniform(0, min(200, ac_data.get("max_payload_kg", 500)))
        s.manifest_weight_error_kg = s.actual_pax_weight_kg - s.declared_pax_weight_kg

        # Is W&B within limits?
        total_error = s.manifest_weight_error_kg + random.uniform(-20, 40)
        s.wb_within_limits   = total_error < 30
        s.weight_exceedance_kg = max(0, total_error - 30)
        s.cg_position = random.choices(
            ["normal", "fwd_limit", "aft_limit", "exceeded"],
            weights=[70, 10, 15, 5], k=1)[0]
        if s.cargo_weight_kg > 150 and random.random() < 0.3:
            s.cg_position = random.choice(["aft_limit", "exceeded"])

        # ── Crew experience axis ─────────────────────────────────────────
        s.pilot_hours_on_type = random.choices(
            [200, 400, 800, 1500, 3000, 6000],
            weights=[5, 15, 30, 25, 15, 10], k=1)[0]
        s.strip_familiarity = random.choices(
            ["familiar", "limited", "unfamiliar"],
            weights=[50, 30, 20] if is_remote else [80, 15, 5], k=1)[0]
        s.recency_days = random.choices(
            [3, 7, 14, 30, 60, 90, 120],
            weights=[10, 15, 25, 25, 12, 8, 5], k=1)[0]
        s.crm_quality = random.choices(
            ["good", "adequate", "poor"],
            weights=[35, 45, 20] if s.single_pilot_ops else [50, 40, 10], k=1)[0]

        # ── Organisational pressure axis ─────────────────────────────────
        # Schedule pressure rises with peak season, late hour, sectors done
        base_pressure = 0.3 if s.is_peak_season else 0.15
        if s.sectors_completed >= 4:
            base_pressure += 0.2
        if s.hour_of_day >= 15:
            base_pressure += 0.15
        s.schedule_pressure = min(base_pressure + random.uniform(-0.1, 0.2), 1.0)
        s.commercial_pressure_from_lodge = s.schedule_pressure * random.uniform(0.6, 1.2)
        s.commercial_pressure_from_lodge = min(s.commercial_pressure_from_lodge, 1.0)

        # Chief Pilot availability — more likely to be airborne in peak season
        chief_pilot_flying_prob = 0.45 if s.is_peak_season else 0.25
        s.chief_pilot_airborne   = random.random() < chief_pilot_flying_prob
        s.chief_pilot_available  = not s.chief_pilot_airborne
        s.aircraft_airborne_simultaneously = random.choices(
            [1, 2, 3, 4, 5, 6],
            weights=[10, 20, 30, 20, 12, 8] if s.is_peak_season else [20, 30, 25, 15, 7, 3],
            k=1)[0]

        # ── Interface quality axis ────────────────────────────────────────
        # Lodge brief quality degrades with pressure and strip remoteness
        lodge_unreliable = is_remote and random.random() < 0.35
        s.lodge_brief_received = not (lodge_unreliable and random.random() < 0.20)
        s.lodge_brief_accurate = s.lodge_brief_received and random.random() > (
            0.30 if is_remote else 0.10)
        s.dispatch_info_complete = random.random() > (
            0.25 if s.chief_pilot_airborne else 0.10)
        s.vhf_coverage  = not (is_remote and random.random() < 0.20)
        s.atc_coverage_available = s.atc_available and s.vhf_coverage

        # ── Maintenance state axis ────────────────────────────────────────
        ac_engine_fr = ac_data["engine"]["failure_rate_per_1000h"]
        s.engine_health = max(0.0, 1.0 - random.gauss(ac_engine_fr * 0.5, 0.05))
        s.deferred_defects = random.choices(
            [0, 1, 2, 3, 4],
            weights=[55, 25, 12, 5, 3], k=1)[0]
        s.mel_item_active = s.deferred_defects > 0 and \
                            ac_data.get("airworthiness", {}).get("mel_applicable", False) and \
                            random.random() < 0.4
        s.latent_defect_present    = random.random() < (0.08 + s.deferred_defects * 0.04)
        s.deferred_defect_known_to_crew = random.random() > 0.20
        s.time_since_last_maintenance_h = random.uniform(10, 200)
        s.time_since_inspection_h  = random.uniform(20, 400)
        s.between_sector_inspection_done = random.random() > (
            0.35 if s.sectors_completed >= 3 else 0.10)
        s.aog_scenario = s.latent_defect_present and random.random() < 0.15

        # ── Derived composite flags ───────────────────────────────────────
        # Last-light risk: late hour + remote strip + no lighting + schedule pressure
        s.last_light_risk = (
            s.hour_of_day >= 16
            and not s.lighting_available
            and s.schedule_pressure > 0.4
            and is_remote
        )

        # Interface compression: chief pilot airborne + multiple aircraft + high pressure
        s.interface_compression_active = (
            s.chief_pilot_airborne
            and s.aircraft_airborne_simultaneously >= 3
        )

        # Single engine at risk
        single_engine_ac = s.aircraft_id in ("AC_C208", "AC_C210", "AC_PC12")
        s.single_engine_at_risk = (
            single_engine_ac
            and s.engine_health < 0.85
            and s.strip_length_usable_m < 600
        )

        # Performance margin — degrades with DA, W/B errors, strip condition
        base_margin = 40.0
        da_penalty  = max(0, (s.density_altitude_ft - 3500) / 100) * 1.5
        wb_penalty  = s.weight_exceedance_kg * 0.3
        soft_penalty = 20 if s.strip_soft else 0
        wet_penalty  = 10 if s.strip_wet else 0
        s.performance_margin_pct = max(
            -20, base_margin - da_penalty - wb_penalty - soft_penalty - wet_penalty
        )

        return s
