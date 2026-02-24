"""
classifier.py — ICAO Hazard Classification and Risk Assessment Engine
Maps an OperationalState to:
  - A primary hazard cluster
  - Contributing factors and degraded barriers
  - ICAO 5x5 severity and likelihood scores
  - Risk rating (LOW / MEDIUM / HIGH / CRITICAL)
  - Narrative description fields for the SMS report
"""

import random
from dataclasses import dataclass, field
from typing import Optional
from .perturbation import OperationalState


# ─── Risk matrix ─────────────────────────────────────────────────────────────

RISK_MATRIX = {
    # risk_index (severity × likelihood) → rating
    range(1,  3):   "LOW",
    range(3,  6):   "LOW",
    range(6,  9):   "MEDIUM",
    range(9,  13):  "HIGH",
    range(13, 17):  "HIGH",
    range(17, 26):  "CRITICAL",
}


def risk_rating(severity: int, likelihood: int) -> str:
    idx = severity * likelihood
    for r, label in RISK_MATRIX.items():
        if idx in r:
            return label
    return "HIGH"


SEVERITY_LABELS = {
    1: "Negligible",
    2: "Minor",
    3: "Major",
    4: "Hazardous",
    5: "Catastrophic",
}

LIKELIHOOD_LABELS = {
    1: "Improbable",
    2: "Unlikely",
    3: "Remote",
    4: "Probable",
    5: "Frequent",
}


# ─── Classified scenario result ───────────────────────────────────────────────

@dataclass
class ClassifiedScenario:
    cluster_id: str
    cluster_name: str
    icao_hazard_taxonomy: str
    failure_initiator_category: str
    initiating_component_id: str
    target_component_id: str
    interface_failure_type: str

    severity: int
    likelihood: int
    risk_index: int
    risk_rating: str

    barriers_degraded: list = field(default_factory=list)
    barriers_effective: list = field(default_factory=list)
    contributing_factors: list = field(default_factory=list)

    hazard_description: str = ""
    top_event: str = ""
    consequences: str = ""
    existing_controls: str = ""
    recommended_actions: str = ""
    occurrence_type: str = ""           # for FORM_001/002 classification
    phase_of_flight: str = "EN_ROUTE"

    # SMS form fields
    description_of_occurrence: str = ""
    potential_consequence: str = ""
    suggested_mitigation: str = ""
    mandatory_triggers: list = field(default_factory=list)
    hazard_categories: list = field(default_factory=list)


# ─── Cluster scoring functions ────────────────────────────────────────────────

def _score_loc_takeoff(s: OperationalState) -> float:
    """Loss of Control — Take-off / Departure"""
    score = 0.0
    if s.density_altitude_ft > 5000:       score += 0.25
    if s.strip_length_usable_m < 600:      score += 0.20
    if s.weight_exceedance_kg > 0:         score += 0.20
    if s.engine_health < 0.85:             score += 0.25
    if s.crosswind_kts > 12:               score += 0.15
    if s.strip_soft or s.strip_wet:        score += 0.10
    if s.performance_margin_pct < 10:      score += 0.30
    if s.aircraft_id == "AC_BE55":         score += 0.10  # Vmc risk
    if s.fatigue_score > 0.6:             score += 0.10
    return score


def _score_cfit(s: OperationalState) -> float:
    """Controlled Flight Into Terrain — Approach"""
    score = 0.0
    if s.visibility_m < 3000:             score += 0.30
    if not s.gpws_fitted:                  score += 0.20
    if s.strip_familiarity == "unfamiliar": score += 0.25
    if s.strip_familiarity == "limited":   score += 0.12
    if s.hour_of_day in range(16, 20):     score += 0.15  # sun angle
    if s.dust_haze:                        score += 0.10
    if s.thunderstorm_present:             score += 0.15
    if s.fatigue_score > 0.5:             score += 0.10
    if not s.atc_coverage_available:       score += 0.10
    if s.strip_type in ("bush_strip",
       "private_bush_strip",
       "private_bush_strip_group"):        score += 0.15
    return score


def _score_fuel_exhaustion(s: OperationalState) -> float:
    """Fuel Exhaustion / Starvation — Multi-sector"""
    score = 0.0
    if s.sectors_completed >= 4:           score += 0.30
    if not s.fuel_at_destination:          score += 0.25
    if s.aircraft_id in ("AC_C210", "AC_C208"): score += 0.10
    if s.thunderstorm_present:             score += 0.15  # diversion required
    if not s.dispatch_info_complete:       score += 0.10
    if s.fuel_on_board_kg < 200:           score += 0.20
    if s.aircraft_id == "AC_C210":         score += 0.10  # tank selection risk
    return score


def _score_wildlife_strike(s: OperationalState) -> float:
    """Wildlife Strike — Take-off or Landing Roll"""
    score = 0.0
    if s.wildlife_on_strip:                score += 0.50
    if not s.lodge_brief_accurate:         score += 0.20
    if s.hour_of_day in range(16, 19):     score += 0.15  # low sun
    if s.dust_haze:                        score += 0.10
    if s.strip_type in ("bush_strip",
       "private_bush_strip",
       "private_bush_strip_group"):        score += 0.15
    if s.is_peak_season:                   score += 0.10  # game concentration
    return score


def _score_weight_balance(s: OperationalState) -> float:
    """Overloading / CG Exceedance"""
    score = 0.0
    if s.weight_exceedance_kg > 0:         score += 0.35
    if s.manifest_weight_error_kg > 30:    score += 0.25
    if s.cg_position in ("aft_limit", "exceeded"): score += 0.30
    if not s.wb_within_limits:             score += 0.20
    if not s.lodge_brief_accurate:         score += 0.10
    if s.cargo_weight_kg > 150:            score += 0.10
    return score


def _score_interface_compression(s: OperationalState) -> float:
    """Multi-function Role Failure — Chief Pilot Overload"""
    score = 0.0
    if s.interface_compression_active:     score += 0.45
    if s.aircraft_airborne_simultaneously >= 4: score += 0.25
    if s.chief_pilot_airborne:             score += 0.20
    if not s.dispatch_info_complete:       score += 0.15
    if s.schedule_pressure > 0.6:         score += 0.10
    return score


def _score_maintenance_defect(s: OperationalState) -> float:
    """Undetected Technical Defect — Contracted AMO Gap"""
    score = 0.0
    if s.latent_defect_present:            score += 0.40
    if s.deferred_defects > 1:             score += 0.20
    if not s.deferred_defect_known_to_crew: score += 0.25
    if not s.between_sector_inspection_done: score += 0.15
    if s.aog_scenario:                     score += 0.20
    if s.time_since_last_maintenance_h > 150: score += 0.10
    if s.aircraft_id in ("AC_C210", "AC_BE55"): score += 0.10  # aging fleet
    return score


def _score_last_light(s: OperationalState) -> float:
    """Day-VFR Limit Exceedance — Schedule Pressure"""
    score = 0.0
    if s.last_light_risk:                  score += 0.60
    if s.commercial_pressure_from_lodge > 0.5: score += 0.20
    if s.sectors_completed >= 5:           score += 0.15
    if not s.lighting_available:           score += 0.10
    if s.schedule_pressure > 0.5:         score += 0.10
    return score


CLUSTER_SCORERS = {
    "CLUSTER_LOC_TAKEOFF":          (_score_loc_takeoff,          "LOC-I",       "TAKE_OFF"),
    "CLUSTER_CFIT":                 (_score_cfit,                  "CFIT",        "APPROACH_LANDING"),
    "CLUSTER_FUEL_EXHAUSTION":      (_score_fuel_exhaustion,       "FUEL",        "EN_ROUTE"),
    "CLUSTER_WILDLIFE_STRIKE":      (_score_wildlife_strike,       "WILDLIFE",    "TAKE_OFF"),
    "CLUSTER_WEIGHT_BALANCE":       (_score_weight_balance,        "LOFW",        "TAKE_OFF"),
    "CLUSTER_INTERFACE_COMPRESSION":(_score_interface_compression, "ORG",         "PRE_FLIGHT"),
    "CLUSTER_MAINTENANCE_DEFECT":   (_score_maintenance_defect,    "MAINT",       "PRE_FLIGHT"),
    "CLUSTER_LAST_LIGHT":           (_score_last_light,            "VFR_NIGHT",   "APPROACH_LANDING"),
}


# ─── Barrier evaluation ───────────────────────────────────────────────────────

def _evaluate_barriers(s: OperationalState, cluster_id: str) -> tuple[list, list]:
    """
    Returns (barriers_degraded, barriers_effective) lists
    based on the operational state.
    """
    degraded  = []
    effective = []

    # FDP monitoring
    if s.fatigue_score > 0.5 or s.fdp_elapsed_h > 9:
        degraded.append("BARRIER_FDP_MONITORING")
    else:
        effective.append("BARRIER_FDP_MONITORING")

    # Preflight inspection
    if not s.between_sector_inspection_done or s.fatigue_score > 0.6:
        degraded.append("BARRIER_PREFLIGHT_INSPECTION")
    else:
        effective.append("BARRIER_PREFLIGHT_INSPECTION")

    # Performance calculation
    if s.performance_margin_pct < 10 or s.weight_exceedance_kg > 30:
        degraded.append("BARRIER_PERFORMANCE_CALCULATION")
    else:
        effective.append("BARRIER_PERFORMANCE_CALCULATION")

    # W&B
    if not s.wb_within_limits or s.manifest_weight_error_kg > 25:
        degraded.append("BARRIER_WEIGHT_AND_BALANCE")
    else:
        effective.append("BARRIER_WEIGHT_AND_BALANCE")

    # Weather minima
    if s.visibility_m < 3000 or (s.thunderstorm_present and s.schedule_pressure > 0.4):
        degraded.append("BARRIER_WEATHER_MINIMA")
    else:
        effective.append("BARRIER_WEATHER_MINIMA")

    # Fuel planning
    if not s.fuel_at_destination and s.sectors_completed >= 4:
        degraded.append("BARRIER_FUEL_PLANNING")
    else:
        effective.append("BARRIER_FUEL_PLANNING")

    # GPWS
    if cluster_id == "CLUSTER_CFIT":
        if s.gpws_fitted:
            effective.append("BARRIER_GPWS")
        else:
            degraded.append("BARRIER_GPWS")

    # Lodge coordination protocol
    if not s.lodge_brief_accurate or not s.lodge_brief_received:
        degraded.append("BARRIER_LODGE_COORDINATION_PROTOCOL")
    else:
        effective.append("BARRIER_LODGE_COORDINATION_PROTOCOL")

    # Strip authorisation
    if s.strip_familiarity == "unfamiliar" or not s.chief_pilot_available:
        degraded.append("BARRIER_STRIP_AUTHORISATION")
    else:
        effective.append("BARRIER_STRIP_AUTHORISATION")

    # MEL
    if s.deferred_defects > 0 and not s.mel_item_active:
        degraded.append("BARRIER_MEL")
    elif s.mel_item_active:
        effective.append("BARRIER_MEL")

    # Contracted AMO oversight
    if s.latent_defect_present or not s.deferred_defect_known_to_crew:
        degraded.append("BARRIER_CONTRACTED_AMO_OVERSIGHT")
    else:
        effective.append("BARRIER_CONTRACTED_AMO_OVERSIGHT")

    # SMS
    if s.interface_compression_active:
        degraded.append("BARRIER_SMS")
    else:
        effective.append("BARRIER_SMS")

    # ELT — always present but may be degraded
    if cluster_id in ("CLUSTER_LOC_TAKEOFF", "CLUSTER_CFIT", "CLUSTER_FUEL_EXHAUSTION"):
        effective.append("BARRIER_ELT")

    return degraded, effective


# ─── Severity / likelihood computation ───────────────────────────────────────

def _compute_severity(s: OperationalState, cluster_id: str) -> int:
    """Compute ICAO severity 1-5."""
    # Base severity per cluster
    base = {
        "CLUSTER_LOC_TAKEOFF":           4,
        "CLUSTER_CFIT":                  5,
        "CLUSTER_FUEL_EXHAUSTION":       4,
        "CLUSTER_WILDLIFE_STRIKE":       3,
        "CLUSTER_WEIGHT_BALANCE":        3,
        "CLUSTER_INTERFACE_COMPRESSION": 2,
        "CLUSTER_MAINTENANCE_DEFECT":    3,
        "CLUSTER_LAST_LIGHT":            3,
    }.get(cluster_id, 3)

    # Modifiers
    if s.engine_health < 0.5:           base = min(5, base + 1)
    if s.single_pilot_ops:              base = min(5, base)
    if s.strip_familiarity == "unfamiliar": base = min(5, base + 1)
    if not s.atc_coverage_available:    base = min(5, base)
    if s.wildlife_on_strip and cluster_id == "CLUSTER_WILDLIFE_STRIKE":
        base = min(5, base + 1)
    if s.weight_exceedance_kg > 50:     base = min(5, base + 1)
    if s.performance_margin_pct < 0:    base = min(5, base + 1)
    if s.last_light_risk:               base = min(5, base + 1)

    # Small random variation to create distribution
    base += random.choices([-1, 0, 0, 1], weights=[10, 50, 30, 10], k=1)[0]
    return max(1, min(5, base))


def _compute_likelihood(s: OperationalState, cluster_id: str,
                        n_degraded: int) -> int:
    """Compute ICAO likelihood 1-5."""
    # Start from degraded barrier count
    base = min(3, 1 + n_degraded // 2)

    # Modifiers
    if s.fatigue_score > 0.7:          base = min(5, base + 1)
    if s.schedule_pressure > 0.7:      base = min(5, base + 1)
    if s.is_peak_season:               base = min(5, base)
    if s.crm_quality == "poor":        base = min(5, base + 1)
    if s.strip_familiarity == "unfamiliar": base = min(5, base + 1)
    if s.recency_days > 90:            base = min(5, base + 1)
    if cluster_id == "CLUSTER_WILDLIFE_STRIKE" and s.is_peak_season:
        base = min(5, base + 1)

    base += random.choices([-1, 0, 0, 1], weights=[15, 45, 30, 10], k=1)[0]
    return max(1, min(5, base))


# ─── Narrative generation ─────────────────────────────────────────────────────

def _build_narrative(s: OperationalState, cluster_id: str,
                     cluster_name: str) -> tuple[str, str, str, str, str]:
    """Returns (description, hazard_desc, top_event, consequences, mitigation)"""

    ac_name = {
        "AC_C208": "Cessna 208B Caravan",
        "AC_PC12": "Pilatus PC-12",
        "AC_C210": "Cessna 210 Centurion",
        "AC_BE55": "Beechcraft Baron 55",
    }.get(s.aircraft_id, s.aircraft_type)

    strip = s.aerodrome_id.replace("ADROME_", "").replace("_", " ").title()
    hour  = f"{s.hour_of_day:02d}:00 LT"
    phase = "take-off" if s.phase_of_flight == "TAKE_OFF" else \
            "approach" if s.phase_of_flight == "APPROACH_LANDING" else "en route"

    sector_desc = f"sector {s.sectors_completed + 1} of the day"
    fatigue_desc = (
        f" The pilot had completed {s.sectors_completed} prior sectors with "
        f"{s.rest_before_duty_h:.0f} hours rest before duty, resulting in elevated "
        f"fatigue (score {s.fatigue_score:.2f}/1.0)."
        if s.fatigue_score > 0.4 else ""
    )
    pressure_desc = (
        f" Lodge schedule pressure was assessed as elevated ({s.schedule_pressure:.0%})."
        if s.commercial_pressure_from_lodge > 0.4 else ""
    )
    da_desc = (
        f" Density altitude at {strip} was approximately {s.density_altitude_ft:,} ft."
        if s.density_altitude_ft > 4500 else ""
    )

    cluster_narratives = {
        "CLUSTER_LOC_TAKEOFF": (
            f"During {phase} from {strip} at {hour} ({sector_desc}), the {ac_name} "
            f"experienced a loss of directional control.{da_desc} Available runway was "
            f"{s.strip_length_usable_m}m. Performance margin estimated at "
            f"{s.performance_margin_pct:.0f}%.{fatigue_desc}{pressure_desc}",
            f"Loss of directional control on departure from short, unprepared strip "
            f"under high density altitude conditions",
            "Runway excursion or ground impact following loss of control on take-off",
            "Aircraft damage / destruction; serious or fatal injury to occupants; "
            "no CFR available at remote strip",
            "Enforce density altitude performance calculations before every departure; "
            "mandate use of performance chart — no experiential assessment. "
            "Review FDP limits for multi-sector days."
        ),
        "CLUSTER_CFIT": (
            f"During visual approach to {strip} at {hour} ({sector_desc}), the {ac_name} "
            f"descended below safe obstacle clearance altitude. Visibility was {s.visibility_m}m. "
            f"GPWS {'not fitted' if not s.gpws_fitted else 'activated but late'}.{fatigue_desc}"
            f" Pilot strip familiarity: {s.strip_familiarity}.{pressure_desc}",
            f"Inadequate terrain clearance during visual approach to remote strip in "
            f"reduced visibility without GPWS protection",
            "Aircraft controlled into terrain or obstacle during approach",
            "Fatal crew and passenger outcome; no IFR missed approach procedure available; "
            "delayed emergency response due to remote location",
            "Mandate GPWS/TAWS installation across fleet. Require minimum pilot hours "
            "on strip before solo operation. Establish hard weather minima for each strip."
        ),
        "CLUSTER_FUEL_EXHAUSTION": (
            f"On {sector_desc} ({strip} sector), the {ac_name} diverted due to "
            f"{'thunderstorm activity' if s.thunderstorm_present else 'weather hold'}. "
            f"Fuel on board: {s.fuel_on_board_kg:.0f}kg. No fuel available at "
            f"{'destination or diversion' if not s.fuel_at_destination else 'diversion'}. "
            f"Multi-sector fuel planning had not accounted for contingency routing.",
            "Insufficient fuel to reach diversion aerodrome following unplanned rerouting "
            "on a multi-sector day without fuel uplift opportunities",
            "Fuel exhaustion / starvation leading to engine failure in flight",
            "Forced landing in remote bush terrain; significant injury risk; "
            "delayed rescue due to no CFR infrastructure",
            "Require mandatory fuel stop planning for all multi-sector days. "
            "Establish minimum fuel-on-board gates at each sector. "
            "Dispatch must verify fuel state before each departure."
        ),
        "CLUSTER_WILDLIFE_STRIKE": (
            f"During {'take-off' if random.random() > 0.5 else 'landing'} at {strip} at {hour}, "
            f"the {ac_name} encountered wildlife on the runway. Lodge liaison report was "
            f"{'not received' if not s.lodge_brief_received else 'received but inaccurate'}. "
            f"{'Low sun angle reduced contrast.' if s.hour_of_day >= 16 else ''}",
            f"Wildlife present on strip not identified or communicated prior to aircraft movement",
            "Wildlife strike on take-off or landing roll causing aircraft damage or loss of control",
            "Aircraft structural damage; potential loss of control; injury to occupants; "
            "no medical facilities at remote strip",
            "Introduce mandatory standardised pre-movement strip inspection protocol for lodge liaisons. "
            "Provide basic aviation awareness training to all lodge ground staff. "
            "Require pilot low pass before landing at remote strips."
        ),
        "CLUSTER_WEIGHT_BALANCE": (
            f"Pre-departure weight and balance for the {ac_name} at {strip} indicated "
            f"an estimated {s.weight_exceedance_kg:.0f}kg exceedance. Passenger weight "
            f"under-declaration estimated at {s.manifest_weight_error_kg:.0f}kg. "
            f"CG position: {s.cg_position.replace('_', ' ')}.",
            "Systematic passenger weight under-declaration leading to W&B limit exceedance "
            "undetected at departure",
            "Aircraft operating outside certified weight and balance envelope",
            "Degraded aircraft performance and handling characteristics; "
            "increased stall speed; reduced control authority",
            "Install certified scales at main base and key strips. "
            "Apply standard passenger weight additions per operator policy. "
            "Require dispatcher sign-off on W&B sheet before every departure."
        ),
        "CLUSTER_INTERFACE_COMPRESSION": (
            f"At {hour}, the Chief Pilot was airborne with "
            f"{s.aircraft_airborne_simultaneously} aircraft simultaneously operating. "
            f"Dispatch function was unmonitored. A schedule disruption at {strip} required "
            f"real-time replanning that was not actioned promptly, resulting in a pilot "
            f"departing without complete briefing information.",
            "Chief Pilot role compression: simultaneously acting as PIC and ops controller "
            "for multiple aircraft with no backup dispatcher",
            "Breakdown of operational oversight during high-tempo multi-aircraft operations",
            "Inadequate pre-departure briefing; undetected hazardous conditions; "
            "delayed response to in-flight emergencies",
            "Define maximum number of simultaneously airborne aircraft when Chief Pilot "
            "is flying. Appoint trained backup dispatcher for peak season. "
            "Formalize handover protocol when Chief Pilot is unavailable."
        ),
        "CLUSTER_MAINTENANCE_DEFECT": (
            f"The {ac_name} departed with a {'latent' if s.latent_defect_present else 'deferred'} "
            f"defect {'not communicated to crew' if not s.deferred_defect_known_to_crew else 'on the tech log'}. "
            f"Time since last maintenance inspection: {s.time_since_last_maintenance_h:.0f}h. "
            f"Between-sector inspection: {'not completed' if not s.between_sector_inspection_done else 'completed'}.",
            "Maintenance defect undetected or not communicated across contracted AMO / crew interface",
            "In-flight technical failure of a system with a pre-existing unresolved defect",
            "Engine or system failure in flight over remote terrain; forced landing; "
            "extended AOG with no maintenance support at location",
            "Mandate structured defect handover briefing between AMO and crew at each release. "
            "Formalise between-sector inspection checklist. "
            "Review contracted AMO communication protocol for deferred defects."
        ),
        "CLUSTER_LAST_LIGHT": (
            f"The {ac_name} departed {strip} at {hour} on {sector_desc}. Cumulative delays "
            f"resulted in the final sector being conducted at or after last light. "
            f"The destination has no lighting. Commercial pressure from the lodge was "
            f"assessed at {s.commercial_pressure_from_lodge:.0%}. "
            f"Schedule pressure: {s.schedule_pressure:.0%}.",
            "Schedule pressure leading to departure into last-light / night conditions "
            "on a day-VFR only operation to an unlit remote strip",
            "Aircraft arriving at unlit remote strip at or after last light — "
            "pilot unable to identify terrain, wildlife, or strip surface",
            "Controlled flight into terrain, wildlife strike, or runway excursion; "
            "no rescue capability at remote location in darkness",
            "Establish hard last-departure times per strip accounting for sector time. "
            "Dispatcher must enforce day-VFR cut-off regardless of lodge pressure. "
            "Safety Manager to audit schedule vs sunset for each seasonal roster period."
        ),
    }

    desc, hazard, top, conseq, mitig = cluster_narratives.get(
        cluster_id,
        ("Scenario generated by AOSML engine.", "Hazard identified.", "Undesired event.",
         "Potential consequences.", "Recommended mitigation.")
    )
    return desc, hazard, top, conseq, mitig


# ─── Contributing factor derivation ──────────────────────────────────────────

def _contributing_factors(s: OperationalState, cluster_id: str) -> list[str]:
    factors = []
    if s.fatigue_score > 0.4:           factors.append("FATIGUE")
    if s.schedule_pressure > 0.4:       factors.append("PROCEDURES_SOPS")
    if s.commercial_pressure_from_lodge > 0.4: factors.append("HUMAN_FACTORS")
    if s.latent_defect_present or s.deferred_defects > 1: factors.append("EQUIPMENT_TECH")
    if not s.lodge_brief_accurate:      factors.append("COMMUNICATION")
    if s.strip_familiarity in ("limited", "unfamiliar"): factors.append("TRAINING")
    if s.is_wet_season or s.density_altitude_ft > 5000:  factors.append("ENVIRONMENT")
    if s.interface_compression_active:  factors.append("HUMAN_FACTORS")
    return list(set(factors)) or ["HUMAN_FACTORS"]


def _hazard_categories(cluster_id: str) -> list[str]:
    return {
        "CLUSTER_LOC_TAKEOFF":           ["FLIGHT_OPS", "AERODROME_ENV"],
        "CLUSTER_CFIT":                  ["FLIGHT_OPS", "AERODROME_ENV"],
        "CLUSTER_FUEL_EXHAUSTION":       ["FLIGHT_OPS", "PROCEDURES_SOPS"],
        "CLUSTER_WILDLIFE_STRIKE":       ["AERODROME_ENV", "GROUND_HANDLING"],
        "CLUSTER_WEIGHT_BALANCE":        ["FLIGHT_OPS", "GROUND_HANDLING"],
        "CLUSTER_INTERFACE_COMPRESSION": ["PROCEDURES_SOPS", "FLIGHT_OPS"],
        "CLUSTER_MAINTENANCE_DEFECT":    ["MAINTENANCE", "PROCEDURES_SOPS"],
        "CLUSTER_LAST_LIGHT":            ["FLIGHT_OPS", "FATIGUE_HF"],
    }.get(cluster_id, ["FLIGHT_OPS"])


def _mandatory_triggers(severity: int, cluster_id: str) -> list[str]:
    if severity < 4:
        return []
    triggers = []
    if cluster_id in ("CLUSTER_LOC_TAKEOFF", "CLUSTER_CFIT", "CLUSTER_FUEL_EXHAUSTION"):
        triggers.append("AIRCRAFT_DAMAGE_LOSS")
        triggers.append("FATAL_SERIOUS_INJURY")
    if cluster_id == "CLUSTER_WILDLIFE_STRIKE":
        triggers.append("AIRCRAFT_DAMAGE_LOSS")
    if cluster_id == "CLUSTER_WEIGHT_BALANCE" and severity >= 4:
        triggers.append("AIRCRAFT_DAMAGE_LOSS")
    return triggers or ["OTHER"]


def _occurrence_type(severity: int, cluster_id: str) -> str:
    if severity == 5:      return "ACCIDENT"
    if severity == 4:      return "SERIOUS_INCIDENT"
    if severity == 3:      return "INCIDENT"
    return "SIG_DEFECT" if cluster_id == "CLUSTER_MAINTENANCE_DEFECT" else "INCIDENT"


# ─── Main classifier ─────────────────────────────────────────────────────────

class HazardClassifier:
    """
    Takes an OperationalState and returns a fully classified scenario.
    """

    def classify(self, s: OperationalState) -> ClassifiedScenario:
        # Score all clusters and select the primary one
        scores = {}
        for cluster_id, (scorer, _, _) in CLUSTER_SCORERS.items():
            sc = scorer(s)
            # Add small noise to prevent ties dominating
            sc += random.uniform(0, 0.05)
            scores[cluster_id] = sc

        # Primary cluster — highest score; secondary adds flavour but doesn't override
        primary_cluster = max(scores, key=scores.__getitem__)
        scorer_fn, icao_tax, phase = CLUSTER_SCORERS[primary_cluster]

        s.phase_of_flight = phase

        # Barrier evaluation
        degraded, effective = _evaluate_barriers(s, primary_cluster)

        # Risk scoring
        severity   = _compute_severity(s, primary_cluster)
        likelihood = _compute_likelihood(s, primary_cluster, len(degraded))
        rating     = risk_rating(severity, likelihood)

        # Initiating component / interface
        initiating, target, iface_type = _initiating_interface(s, primary_cluster)

        # Narratives
        desc, hazard, top, conseq, mitig = _build_narrative(s, primary_cluster,
                                                             primary_cluster)

        # Form fields
        cf       = _contributing_factors(s, primary_cluster)
        haz_cats = _hazard_categories(primary_cluster)
        triggers = _mandatory_triggers(severity, primary_cluster)
        occ_type = _occurrence_type(severity, primary_cluster)

        return ClassifiedScenario(
            cluster_id                = primary_cluster,
            cluster_name              = primary_cluster.replace("CLUSTER_", "").replace("_", " ").title(),
            icao_hazard_taxonomy      = icao_tax,
            failure_initiator_category = _initiator_category(s, primary_cluster),
            initiating_component_id   = initiating,
            target_component_id       = target,
            interface_failure_type    = iface_type,
            severity                  = severity,
            likelihood                = likelihood,
            risk_index                = severity * likelihood,
            risk_rating               = rating,
            barriers_degraded         = degraded,
            barriers_effective        = effective,
            contributing_factors      = cf,
            hazard_description        = hazard,
            top_event                 = top,
            consequences              = conseq,
            recommended_actions       = mitig,
            occurrence_type           = occ_type,
            phase_of_flight           = phase,
            description_of_occurrence = desc,
            potential_consequence     = conseq,
            suggested_mitigation      = mitig,
            mandatory_triggers        = triggers,
            hazard_categories         = haz_cats,
        )


def _initiating_interface(s: OperationalState, cluster_id: str) -> tuple[str, str, str]:
    """Returns (initiating_component, target_component, interface_failure_type)"""
    mapping = {
        "CLUSTER_LOC_TAKEOFF":           ("COMP_PILOTS",        "COMP_AIRCRAFT_FLEET", "performance_miscalculation"),
        "CLUSTER_CFIT":                  ("COMP_PILOTS",        "COMP_AIRCRAFT_FLEET", "terrain_awareness_failure"),
        "CLUSTER_FUEL_EXHAUSTION":       ("COMP_DISPATCH",      "COMP_PILOTS",         "fuel_planning_information_gap"),
        "CLUSTER_WILDLIFE_STRIKE":       ("COMP_LODGE_LIAISONS","COMP_PILOTS",         "strip_condition_not_communicated"),
        "CLUSTER_WEIGHT_BALANCE":        ("COMP_PASSENGERS",    "COMP_PILOTS",         "weight_declaration_error"),
        "CLUSTER_INTERFACE_COMPRESSION": ("COMP_CHIEF_PILOT",   "COMP_DISPATCH",       "role_compression_oversight_gap"),
        "CLUSTER_MAINTENANCE_DEFECT":    ("COMP_CONTRACTED_AMO","COMP_PILOTS",         "defect_handover_failure"),
        "CLUSTER_LAST_LIGHT":            ("COMP_LODGE_LIAISONS","COMP_PILOTS",         "schedule_pressure_vfr_exceedance"),
    }
    return mapping.get(cluster_id, ("COMP_PILOTS", "COMP_AIRCRAFT_FLEET", "operational_failure"))


def _initiator_category(s: OperationalState, cluster_id: str) -> str:
    return {
        "CLUSTER_LOC_TAKEOFF":           "human_factors",
        "CLUSTER_CFIT":                  "human_factors",
        "CLUSTER_FUEL_EXHAUSTION":       "organisational",
        "CLUSTER_WILDLIFE_STRIKE":       "environmental",
        "CLUSTER_WEIGHT_BALANCE":        "human_factors",
        "CLUSTER_INTERFACE_COMPRESSION": "organisational",
        "CLUSTER_MAINTENANCE_DEFECT":    "technical",
        "CLUSTER_LAST_LIGHT":            "organisational",
    }.get(cluster_id, "human_factors")
