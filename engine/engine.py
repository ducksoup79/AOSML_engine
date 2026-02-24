"""
engine.py — AOSML Scenario Engine Orchestrator
Main entry point. Reads the AOSML system definition, runs the
perturbation → classification → agent pipeline for N scenarios,
and writes structured output + a summary analytics report.
"""

import sys
import json
import uuid
import random
import datetime
import time
from pathlib import Path
from collections import Counter, defaultdict

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from engine.loader import AOSMLSystem
from engine.perturbation import PerturbationEngine
from engine.classifier import HazardClassifier
from agent.agent import SafetyAgent


def generate_run_id() -> str:
    ts = datetime.datetime.utcnow().strftime("%Y%m%d-%H%M%S")
    return f"RUN-{ts}-{str(uuid.uuid4())[:6].upper()}"


def generate_scenario_id(run_id: str, n: int) -> str:
    short = run_id.split("-")[1]  # date portion
    return f"SCN-{short}-{n:05d}"


def run_engine(
    aosml_path: str,
    output_dir: str,
    scenario_count: int = None,
    seed: int = None,
    verbose: bool = True,
) -> dict:
    """
    Full pipeline:
      1. Load AOSML system definition
      2. For each scenario: perturb → classify → assemble → write
      3. Generate analytics summary
      4. Return summary dict
    """

    if seed is not None:
        random.seed(seed)

    start_time = time.time()

    # ── Load system ────────────────────────────────────────────────────────
    system = AOSMLSystem(aosml_path)
    if verbose:
        print("\n" + "═" * 60)
        print("  AOSML SCENARIO ENGINE — Skylink Charter")
        print("═" * 60)
        print(system.summary())
        print()

    target = scenario_count or system.target_count
    run_id = generate_run_id()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    output_jsonl  = out_dir / f"{run_id}_scenarios.jsonl"
    summary_json  = out_dir / f"{run_id}_summary.json"
    analytics_txt = out_dir / f"{run_id}_analytics.txt"

    # ── Initialise components ──────────────────────────────────────────────
    perturber  = PerturbationEngine(system)
    classifier = HazardClassifier()
    agent      = SafetyAgent(run_id, str(output_jsonl), system.metadata["operator_name"])

    # ── Analytics accumulators ─────────────────────────────────────────────
    cluster_counts    = Counter()
    risk_rating_counts = Counter()
    severity_counts   = Counter()
    likelihood_counts = Counter()
    aircraft_counts   = Counter()
    aerodrome_counts  = Counter()
    report_type_counts = Counter()
    barrier_degraded_counts = Counter()
    barrier_effective_counts = Counter()
    cf_counts         = Counter()
    month_counts      = Counter()
    fatigue_high_count = 0
    compression_count  = 0
    last_light_count   = 0
    wildlife_count     = 0
    risk_indices       = []
    severity5_scenarios = []

    if verbose:
        print(f"  Run ID      : {run_id}")
        print(f"  Target      : {target:,} scenarios")
        print(f"  Output      : {output_jsonl.name}")
        print()

    # ── Main generation loop ───────────────────────────────────────────────
    progress_step = max(1, target // 20)

    for i in range(1, target + 1):
        scenario_id = generate_scenario_id(run_id, i)

        # Pipeline
        state      = perturber.sample()
        classified = classifier.classify(state)
        payload    = agent.assemble(state, classified, scenario_id)
        agent.write(payload)

        # Accumulate analytics
        cluster_counts[classified.cluster_id]       += 1
        risk_rating_counts[classified.risk_rating]  += 1
        severity_counts[classified.severity]        += 1
        likelihood_counts[classified.likelihood]    += 1
        aircraft_counts[state.aircraft_id]          += 1
        aerodrome_counts[state.aerodrome_id]        += 1
        report_type_counts[payload["sms_report"]["report_type_code"]] += 1
        month_counts[state.month]                   += 1
        risk_indices.append(classified.risk_index)

        for b in classified.barriers_degraded:
            barrier_degraded_counts[b] += 1
        for b in classified.barriers_effective:
            barrier_effective_counts[b] += 1
        for cf in classified.contributing_factors:
            cf_counts[cf] += 1

        if state.fatigue_score > 0.6:      fatigue_high_count += 1
        if state.interface_compression_active: compression_count += 1
        if state.last_light_risk:          last_light_count += 1
        if state.wildlife_on_strip:        wildlife_count += 1

        # Keep top-10 catastrophic scenarios for the report
        if classified.severity == 5 and len(severity5_scenarios) < 10:
            severity5_scenarios.append({
                "scenario_id":   scenario_id,
                "cluster":       classified.cluster_id,
                "aircraft":      state.aircraft_id,
                "aerodrome":     state.aerodrome_id,
                "risk_index":    classified.risk_index,
                "risk_rating":   classified.risk_rating,
                "description":   classified.description_of_occurrence[:120] + "...",
            })

        if verbose and i % progress_step == 0:
            pct = i / target * 100
            bar = "█" * int(pct // 5) + "░" * (20 - int(pct // 5))
            print(f"  [{bar}] {pct:5.1f}%  ({i:,} / {target:,})", end="\r")

    agent.close()
    elapsed = time.time() - start_time

    if verbose:
        print(f"\n\n  ✓ Generated {target:,} scenarios in {elapsed:.1f}s")

    # ── Compute summary statistics ─────────────────────────────────────────
    avg_risk   = sum(risk_indices) / len(risk_indices)
    max_risk   = max(risk_indices)

    cluster_label = {
        "CLUSTER_LOC_TAKEOFF":           "Loss of Control — Take-off",
        "CLUSTER_CFIT":                  "CFIT — Approach",
        "CLUSTER_FUEL_EXHAUSTION":       "Fuel Exhaustion",
        "CLUSTER_WILDLIFE_STRIKE":       "Wildlife Strike",
        "CLUSTER_WEIGHT_BALANCE":        "W&B Exceedance",
        "CLUSTER_INTERFACE_COMPRESSION": "Interface Compression",
        "CLUSTER_MAINTENANCE_DEFECT":    "Maintenance Defect",
        "CLUSTER_LAST_LIGHT":            "Last Light VFR",
    }

    summary = {
        "run_metadata": {
            "run_id":              run_id,
            "aosml_path":          aosml_path,
            "operator":            system.metadata["operator_name"],
            "total_scenarios":     target,
            "generated_at":        datetime.datetime.utcnow().isoformat() + "Z",
            "elapsed_seconds":     round(elapsed, 2),
            "scenarios_per_sec":   round(target / elapsed, 1),
        },
        "risk_distribution": {
            "by_rating":    dict(risk_rating_counts.most_common()),
            "by_severity":  {str(k): v for k, v in sorted(severity_counts.items())},
            "by_likelihood":{str(k): v for k, v in sorted(likelihood_counts.items())},
            "avg_risk_index":   round(avg_risk, 2),
            "max_risk_index":   max_risk,
            "critical_count":   risk_rating_counts.get("CRITICAL", 0),
            "high_count":       risk_rating_counts.get("HIGH", 0),
        },
        "cluster_distribution": {
            cluster_label.get(k, k): v
            for k, v in cluster_counts.most_common()
        },
        "report_type_distribution": dict(report_type_counts.most_common()),
        "aircraft_distribution":    dict(aircraft_counts.most_common()),
        "aerodrome_distribution":   dict(aerodrome_counts.most_common()),
        "top_barriers_degraded":    dict(barrier_degraded_counts.most_common(10)),
        "top_barriers_effective":   dict(barrier_effective_counts.most_common(10)),
        "top_contributing_factors": dict(cf_counts.most_common()),
        "operational_risk_flags": {
            "high_fatigue_scenarios_pct":   round(fatigue_high_count / target * 100, 1),
            "interface_compression_pct":    round(compression_count / target * 100, 1),
            "last_light_risk_pct":          round(last_light_count / target * 100, 1),
            "wildlife_on_strip_pct":        round(wildlife_count / target * 100, 1),
        },
        "top_catastrophic_scenarios": severity5_scenarios,
        "output_files": {
            "scenarios_jsonl": str(output_jsonl),
            "summary_json":    str(summary_json),
            "analytics_txt":   str(analytics_txt),
        }
    }

    # ── Write summary JSON ─────────────────────────────────────────────────
    with open(summary_json, "w") as f:
        json.dump(summary, f, indent=2)

    # ── Write human-readable analytics report ──────────────────────────────
    _write_analytics(analytics_txt, summary, target)

    if verbose:
        _print_analytics(summary)

    return summary


def _write_analytics(path: Path, s: dict, total: int):
    lines = []
    lines.append("=" * 65)
    lines.append("  AOSML SCENARIO ENGINE — ANALYTICS REPORT")
    lines.append(f"  {s['run_metadata']['operator']}")
    lines.append(f"  Run ID : {s['run_metadata']['run_id']}")
    lines.append(f"  Date   : {s['run_metadata']['generated_at'][:10]}")
    lines.append("=" * 65)
    lines.append("")

    lines.append("RISK DISTRIBUTION")
    lines.append("-" * 40)
    for rating, count in sorted(s["risk_distribution"]["by_rating"].items()):
        pct = count / total * 100
        bar = "█" * int(pct / 2)
        lines.append(f"  {rating:<10} {count:>6,}  ({pct:5.1f}%)  {bar}")
    lines.append(f"\n  Avg risk index : {s['risk_distribution']['avg_risk_index']}")
    lines.append(f"  Max risk index : {s['risk_distribution']['max_risk_index']}")
    lines.append("")

    lines.append("HAZARD CLUSTER DISTRIBUTION")
    lines.append("-" * 40)
    for cluster, count in s["cluster_distribution"].items():
        pct = count / total * 100
        lines.append(f"  {cluster:<40} {count:>6,}  ({pct:5.1f}%)")
    lines.append("")

    lines.append("TOP 10 MOST FREQUENTLY DEGRADED BARRIERS")
    lines.append("-" * 40)
    for barrier, count in list(s["top_barriers_degraded"].items())[:10]:
        pct = count / total * 100
        lines.append(f"  {barrier:<45} {pct:5.1f}%")
    lines.append("")

    lines.append("OPERATIONAL RISK FLAGS")
    lines.append("-" * 40)
    flags = s["operational_risk_flags"]
    lines.append(f"  High fatigue scenarios     : {flags['high_fatigue_scenarios_pct']}%")
    lines.append(f"  Interface compression      : {flags['interface_compression_pct']}%")
    lines.append(f"  Last-light risk            : {flags['last_light_risk_pct']}%")
    lines.append(f"  Wildlife on strip          : {flags['wildlife_on_strip_pct']}%")
    lines.append("")

    lines.append("REPORT TYPE DISTRIBUTION")
    lines.append("-" * 40)
    for rt, count in s["report_type_distribution"].items():
        lines.append(f"  {rt} : {count:,}  ({count/total*100:.1f}%)")
    lines.append("")

    lines.append("=" * 65)
    path.write_text("\n".join(lines))


def _print_analytics(s: dict):
    total = s["run_metadata"]["total_scenarios"]
    print("\n" + "─" * 60)
    print("  RISK DISTRIBUTION")
    print("─" * 60)
    for rating in ["CRITICAL", "HIGH", "MEDIUM", "LOW"]:
        count = s["risk_distribution"]["by_rating"].get(rating, 0)
        pct   = count / total * 100
        bar   = "█" * int(pct / 3)
        print(f"  {rating:<10} {count:>6,}  ({pct:5.1f}%)  {bar}")

    print("\n  TOP HAZARD CLUSTERS")
    print("─" * 60)
    for cluster, count in list(s["cluster_distribution"].items())[:5]:
        pct = count / total * 100
        print(f"  {cluster:<42} {count:>5,}  ({pct:4.1f}%)")

    print("\n  TOP DEGRADED BARRIERS")
    print("─" * 60)
    for barrier, count in list(s["top_barriers_degraded"].items())[:5]:
        pct = count / total * 100
        print(f"  {barrier:<45} {pct:4.1f}%")

    print("\n  OPERATIONAL FLAGS")
    print("─" * 60)
    flags = s["operational_risk_flags"]
    print(f"  High fatigue scenarios   : {flags['high_fatigue_scenarios_pct']}%")
    print(f"  Interface compression    : {flags['interface_compression_pct']}%")
    print(f"  Last-light VFR risk      : {flags['last_light_risk_pct']}%")
    print(f"  Wildlife on strip        : {flags['wildlife_on_strip_pct']}%")
    print()
