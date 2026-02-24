#!/usr/bin/env python3
"""
run.py — AOSML Scenario Engine CLI Entry Point

Usage:
    python run.py --aosml skylink_charter_AOSML_v1.yaml
    python run.py --aosml skylink_charter_AOSML_v1.yaml --count 500 --seed 42
    python run.py --aosml skylink_charter_AOSML_v1.yaml --count 5000 --output ./output
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from engine.engine import run_engine


def main():
    parser = argparse.ArgumentParser(
        description="AOSML Safety Scenario Engine — Skylink Charter"
    )
    parser.add_argument(
        "--aosml", required=True,
        help="Path to the AOSML system definition YAML file"
    )
    parser.add_argument(
        "--count", type=int, default=None,
        help="Number of scenarios to generate (overrides AOSML target_scenario_count)"
    )
    parser.add_argument(
        "--output", default="./output",
        help="Output directory for JSONL and summary files (default: ./output)"
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Random seed for reproducible runs"
    )
    parser.add_argument(
        "--quiet", action="store_true",
        help="Suppress progress output"
    )

    args = parser.parse_args()

    if not Path(args.aosml).exists():
        print(f"ERROR: AOSML file not found: {args.aosml}")
        sys.exit(1)

    summary = run_engine(
        aosml_path     = args.aosml,
        output_dir     = args.output,
        scenario_count = args.count,
        seed           = args.seed,
        verbose        = not args.quiet,
    )

    print(f"\n  Output files:")
    for label, path in summary["output_files"].items():
        print(f"    {label:<20} → {path}")
    print()


if __name__ == "__main__":
    main()
