"""
agent.py — Safety Management Agent
Receives a classified scenario and OperationalState, assembles a
fully-structured SMS database JSON payload, and writes it to the
output queue (file, database, or API endpoint).
"""

import json
import uuid
import random
import datetime
from pathlib import Path
from engine.perturbation import OperationalState
from engine.classifier import ClassifiedScenario


# ─── Aircraft registration pool (simulated fleet) ────────────────────────────

FLEET_REGS = {
    "AC_C208": ["A2-SKA", "A2-SKB", "A2-SKC", "A2-SKD"],
    "AC_PC12": ["A2-SKE", "A2-SKF"],
    "AC_C210": ["A2-SKG", "A2-SKH", "A2-SKI"],
    "AC_BE55": ["A2-SKJ", "A2-SKK"],
}

AERODROME_ICAO = {
    "ADROME_FBMN":              "FBMN",
    "ADROME_FBKE":              "FBKE",
    "ADROME_SAVUTI":            "FBSV",
    "ADROME_LINYANTI":          None,
    "ADROME_OKAVANGO_DELTA":    None,
    "ADROME_CONCESSION_STRIPS": None,
}

AERODROME_NAMES = {
    "ADROME_FBMN":              "Maun International Airport",
    "ADROME_FBKE":              "Kasane Airport",
    "ADROME_SAVUTI":            "Savuti Airstrip",
    "ADROME_LINYANTI":          "Linyanti / Selinda Airstrip",
    "ADROME_OKAVANGO_DELTA":    "Okavango Delta Strip",
    "ADROME_CONCESSION_STRIPS": "Northern Concession Strip",
}

LODGE_ROUTES = {
    "ADROME_SAVUTI":            ["FBMN-FBSV", "FBKE-FBSV", "FBSV-FBMN"],
    "ADROME_LINYANTI":          ["FBMN-LINYANTI", "FBKE-LINYANTI"],
    "ADROME_OKAVANGO_DELTA":    ["FBMN-XIGERA", "FBMN-CHIEFS", "FBMN-MOMBO"],
    "ADROME_CONCESSION_STRIPS": ["FBMN-JAO", "FBMN-VUMBURA", "FBKE-DUMATAU"],
    "ADROME_FBMN":              ["FBKE-FBMN", "FBSV-FBMN"],
    "ADROME_FBKE":              ["FBMN-FBKE", "FBSV-FBKE"],
}


class SafetyAgent:
    """
    Assembles SMS payload JSON from scenario components.
    Supports writing to: JSONL file, stdout, or (future) HTTP POST.
    """

    def __init__(self, run_id: str, output_path: str, operator_name: str = "Skylink Charter (Pty) Ltd"):
        self.run_id        = run_id
        self.output_path   = Path(output_path)
        self.operator_name = operator_name
        self._counter      = 0
        self._written      = 0
        # Open output file in append mode
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.output_path, "w", encoding="utf-8")

    def assemble(
        self,
        state: OperationalState,
        scenario: ClassifiedScenario,
        scenario_id: str,
    ) -> dict:
        """Build the complete SMS database payload dict."""

        self._counter += 1

        # ── Temporal context ─────────────────────────────────────────────
        base_date = datetime.date(2025, state.month, 1)
        day_offset = random.randint(0, 27)
        occurrence_date = base_date + datetime.timedelta(days=day_offset)
        occurrence_time = datetime.time(state.hour_of_day, random.randint(0, 59))
        report_date = occurrence_date + datetime.timedelta(days=random.randint(0, 2))

        # ── Aircraft ─────────────────────────────────────────────────────
        reg = random.choice(FLEET_REGS.get(state.aircraft_id, ["A2-SKX"]))
        ac_type_map = {
            "AC_C208": "Cessna 208B Grand Caravan",
            "AC_PC12": "Pilatus PC-12 NG",
            "AC_C210": "Cessna 210 Centurion",
            "AC_BE55": "Beechcraft Baron 55",
        }

        # ── Aerodrome ────────────────────────────────────────────────────
        icao     = AERODROME_ICAO.get(state.aerodrome_id)
        location = AERODROME_NAMES.get(state.aerodrome_id, state.aerodrome_id)
        route    = random.choice(LODGE_ROUTES.get(state.aerodrome_id, ["FBMN-FBSV"]))

        # ── Report type and reference ─────────────────────────────────────
        report_type = {4: "FORM_001", 5: "FORM_001",
                       3: "FORM_002", 2: "FORM_002",
                       1: "FORM_003"}.get(scenario.severity, "FORM_003")
        ref_prefix  = {
            "FORM_001": "MOR", "FORM_002": "IOR", "FORM_003": "VHR"
        }[report_type]
        reference_no = f"SKY-{ref_prefix}-{occurrence_date.year}-{self._counter:05d}"

        # ── Assemble the payload ──────────────────────────────────────────
        payload = {
            # ── Simulation metadata ──────────────────────────────────────
            "simulation_metadata": {
                "simulation_run_id":   self.run_id,
                "scenario_id":         scenario_id,
                "is_simulated":        True,
                "aosml_version":       "1.0",
                "operation_name":      self.operator_name,
                "generated_at":        datetime.datetime.utcnow().isoformat() + "Z",
            },

            # ── sms_report (hub table) ───────────────────────────────────
            "sms_report": {
                "reference_no":              reference_no,
                "report_type_code":          report_type,
                "reporter_anonymous":        report_type == "FORM_003",
                "date_of_report":            report_date.isoformat(),
                "date_of_occurrence":        occurrence_date.isoformat(),
                "time_of_occurrence":        occurrence_time.strftime("%H:%M"),
                "time_zone":                 "LT",
                "aerodrome_icao":            icao,
                "location_free_text":        location if not icao else None,
                "aircraft_registration":     reg,
                "aircraft_type_icao":        state.aircraft_type,
                "aircraft_type_name":        ac_type_map.get(state.aircraft_id, state.aircraft_type),
                "flight_number_route":       route,
                "phase_of_flight_code":      scenario.phase_of_flight,
                "description_of_occurrence": scenario.description_of_occurrence,
                "immediate_actions_taken":   _immediate_actions(scenario.cluster_id),
                "potential_consequence":     scenario.potential_consequence,
                "suggested_mitigation":      scenario.suggested_mitigation,
                "is_simulated":              True,
                "simulation_scenario_id":    scenario_id,
                "simulation_run_id":         self.run_id,
            },

            # ── Type-specific extension table ────────────────────────────
            "form_extension": _form_extension(report_type, scenario, state),

            # ── Contributing factors (junction table rows) ───────────────
            "contributing_factors": scenario.contributing_factors,

            # ── Hazard categories (junction table rows) ──────────────────
            "hazard_categories": scenario.hazard_categories,

            # ── Mandatory triggers (junction table rows, FORM_001 only) ──
            "mandatory_triggers": scenario.mandatory_triggers if report_type == "FORM_001" else [],

            # ── Notification log (FORM_001 only, auto-populated) ─────────
            "notification_log": _notification_log(report_type, scenario.severity),

            # ── Risk assessment ──────────────────────────────────────────
            "risk_assessment": {
                "assessed_by":           "AOSML_SIM_ENGINE_v1.0",
                "severity_level":         scenario.severity,
                "severity_label":         {1:"Negligible",2:"Minor",3:"Major",
                                           4:"Hazardous",5:"Catastrophic"}[scenario.severity],
                "likelihood_level":       scenario.likelihood,
                "likelihood_label":       {1:"Improbable",2:"Unlikely",3:"Remote",
                                           4:"Probable",5:"Frequent"}[scenario.likelihood],
                "risk_index":             scenario.risk_index,
                "risk_rating_code":       scenario.risk_rating,
                "hazard_description":     scenario.hazard_description,
                "top_event":              scenario.top_event,
                "consequences":           scenario.consequences,
                "existing_controls":      _existing_controls(scenario.barriers_effective),
                "recommended_actions":    scenario.recommended_actions,
                "barriers_degraded":      scenario.barriers_degraded,
                "barriers_effective":     scenario.barriers_effective,
            },

            # ── Simulation scenario record ───────────────────────────────
            "simulation_scenario": {
                "scenario_id":                scenario_id,
                "run_id":                     self.run_id,
                "initiating_component_id":    scenario.initiating_component_id,
                "target_component_id":        scenario.target_component_id,
                "interface_failure_type":     scenario.interface_failure_type,
                "failure_initiator_category": scenario.failure_initiator_category,
                "hazard_type":                scenario.cluster_name,
                "icao_hazard_taxonomy":       scenario.icao_hazard_taxonomy,
                "barriers_degraded":          scenario.barriers_degraded,
                "barriers_effective":         scenario.barriers_effective,
                "severity_level":             scenario.severity,
                "likelihood_level":           scenario.likelihood,
                "risk_rating_code":           scenario.risk_rating,
            },

            # ── Operational state snapshot (for analysis / replay) ───────
            "operational_state_snapshot": {
                "month":                        state.month,
                "hour_of_day":                  state.hour_of_day,
                "is_wet_season":                state.is_wet_season,
                "is_peak_season":               state.is_peak_season,
                "aircraft_id":                  state.aircraft_id,
                "aircraft_type":                state.aircraft_type,
                "aerodrome_id":                 state.aerodrome_id,
                "strip_length_usable_m":        state.strip_length_usable_m,
                "fatigue_score":                round(state.fatigue_score, 3),
                "fdp_elapsed_h":                round(state.fdp_elapsed_h, 1),
                "sectors_completed":            state.sectors_completed,
                "rest_before_duty_h":           state.rest_before_duty_h,
                "density_altitude_ft":          state.density_altitude_ft,
                "visibility_m":                 state.visibility_m,
                "thunderstorm_present":         state.thunderstorm_present,
                "crosswind_kts":                state.crosswind_kts,
                "strip_wet":                    state.strip_wet,
                "strip_soft":                   state.strip_soft,
                "wildlife_on_strip":            state.wildlife_on_strip,
                "weight_exceedance_kg":         round(state.weight_exceedance_kg, 1),
                "manifest_weight_error_kg":     round(state.manifest_weight_error_kg, 1),
                "cg_position":                  state.cg_position,
                "performance_margin_pct":       round(state.performance_margin_pct, 1),
                "engine_health":                round(state.engine_health, 3),
                "deferred_defects":             state.deferred_defects,
                "latent_defect_present":        state.latent_defect_present,
                "schedule_pressure":            round(state.schedule_pressure, 2),
                "commercial_pressure_lodge":    round(state.commercial_pressure_from_lodge, 2),
                "chief_pilot_airborne":         state.chief_pilot_airborne,
                "aircraft_airborne_sim":        state.aircraft_airborne_simultaneously,
                "interface_compression_active": state.interface_compression_active,
                "lodge_brief_accurate":         state.lodge_brief_accurate,
                "dispatch_info_complete":       state.dispatch_info_complete,
                "strip_familiarity":            state.strip_familiarity,
                "pilot_hours_on_type":          state.pilot_hours_on_type,
                "crm_quality":                  state.crm_quality,
                "last_light_risk":              state.last_light_risk,
                "single_engine_at_risk":        state.single_engine_at_risk,
                "fuel_at_destination":          state.fuel_at_destination,
                "gpws_fitted":                  state.gpws_fitted,
            }
        }

        return payload

    def write(self, payload: dict) -> None:
        """Write one payload as a JSONL record."""
        self._fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._written += 1

    def close(self) -> int:
        self._fh.close()
        return self._written


# ─── Helper functions ─────────────────────────────────────────────────────────

def _form_extension(report_type: str, scenario: ClassifiedScenario,
                    state: OperationalState) -> dict:
    if report_type == "FORM_001":
        return {
            "occurrence_type_code": scenario.occurrence_type,
            "reporting_person_designation": random.choice([
                "Captain", "First Officer", "Safety Manager", "Chief Pilot"
            ]),
            "accountable_exec_notified": scenario.severity >= 4,
        }
    elif report_type == "FORM_002":
        return {
            "occurrence_type_code": random.choice([
                "NEAR_MISS", "PROCEDURAL_DEV", "TECH_DEFECT"
            ]),
            "reporter_designation": random.choice([
                "Captain", "First Officer", "Dispatcher", "Ground Ops"
            ]),
            "sm_risk_assessment_reqd": scenario.severity >= 3,
            "sm_investigation_reqd":   scenario.severity >= 3,
        }
    else:  # FORM_003
        return {
            "operational_area": {
                "CLUSTER_LOC_TAKEOFF":           "Flight operations",
                "CLUSTER_CFIT":                  "Flight operations",
                "CLUSTER_FUEL_EXHAUSTION":       "Flight operations",
                "CLUSTER_WILDLIFE_STRIKE":       "Aerodrome / environment",
                "CLUSTER_WEIGHT_BALANCE":        "Ground handling",
                "CLUSTER_INTERFACE_COMPRESSION": "Procedures / SOPs",
                "CLUSTER_MAINTENANCE_DEFECT":    "Maintenance",
                "CLUSTER_LAST_LIGHT":            "Flight operations",
            }.get(scenario.cluster_id, "Flight operations"),
            "reporter_designation": random.choice([
                "Captain", "First Officer", "Dispatcher", "Anonymous"
            ]),
            "sm_forwarded_to_hirm": scenario.severity >= 2,
        }


def _immediate_actions(cluster_id: str) -> str:
    actions = {
        "CLUSTER_LOC_TAKEOFF":
            "Abort take-off / recover aircraft. Evacuate if required. "
            "Notify Maun ATC and Safety Manager. Ground aircraft pending inspection.",
        "CLUSTER_CFIT":
            "Declare emergency. Execute go-around / missed approach if able. "
            "Notify ATC. Safety Manager notified on ground.",
        "CLUSTER_FUEL_EXHAUSTION":
            "Declare MAYDAY. Identify nearest suitable landing area. "
            "Notify ATC of fuel state. Initiate forced landing procedure.",
        "CLUSTER_WILDLIFE_STRIKE":
            "Abort take-off or landing if able. Inspect aircraft for damage. "
            "Report to lodge liaison and Safety Manager. Complete wildlife strike report.",
        "CLUSTER_WEIGHT_BALANCE":
            "Ground aircraft. Recalculate W&B with corrected figures. "
            "Obtain actual passenger weights if possible. Report to Safety Manager.",
        "CLUSTER_INTERFACE_COMPRESSION":
            "Chief Pilot stood down from dispatch duties. Backup dispatcher appointed. "
            "All aircraft held pending confirmed briefings.",
        "CLUSTER_MAINTENANCE_DEFECT":
            "Ground aircraft. Notify CAMO and contracted AMO. "
            "Inspect defect before any further flight. Complete tech log entry.",
        "CLUSTER_LAST_LIGHT":
            "Aircraft held at origin or diversion. "
            "Passengers accommodated at lodge or nearest facility. "
            "Chief Pilot and Safety Manager notified.",
    }
    return actions.get(cluster_id, "Aircraft grounded. Safety Manager notified.")


def _notification_log(report_type: str, severity: int) -> list:
    if report_type != "FORM_001":
        return []
    entries = [{"authority_code": "SACAA_OPS", "notified": True}]
    if severity == 5:
        entries.append({"authority_code": "AID", "notified": True})
    if severity >= 4:
        entries.append({"authority_code": "AERODROME", "notified": severity >= 4})
        entries.append({"authority_code": "OWNER_LESSOR", "notified": True})
    return entries


def _existing_controls(barriers_effective: list) -> str:
    if not barriers_effective:
        return "No barriers identified as effective in this scenario."
    labels = {
        "BARRIER_ELT":                     "Emergency Locator Transmitter",
        "BARRIER_GPWS":                    "Ground Proximity Warning System",
        "BARRIER_STALL_WARNING":           "Stall Warning System",
        "BARRIER_MEL":                     "Minimum Equipment List",
        "BARRIER_PREFLIGHT_INSPECTION":    "Preflight Inspection",
        "BARRIER_PERFORMANCE_CALCULATION": "Performance Calculation",
        "BARRIER_WEATHER_MINIMA":          "Weather Minima Assessment",
        "BARRIER_WEIGHT_AND_BALANCE":      "Weight and Balance Calculation",
        "BARRIER_FUEL_PLANNING":           "Fuel Planning",
        "BARRIER_FDP_MONITORING":          "Flight Duty Period Monitoring",
        "BARRIER_SMS":                     "Safety Management System",
        "BARRIER_STRIP_AUTHORISATION":     "Strip Authorisation Process",
        "BARRIER_RECURRENT_TRAINING":      "Recurrent Training and Checking",
        "BARRIER_LODGE_COORDINATION_PROTOCOL": "Lodge Ground Liaison Protocol",
        "BARRIER_CONTRACTED_AMO_OVERSIGHT":"Contracted AMO CAMO Oversight",
    }
    return "; ".join(labels.get(b, b) for b in barriers_effective[:5])
