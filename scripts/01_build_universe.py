#!/usr/bin/env python3
"""Build data/deal_universe.csv from the curated seed set and validate it."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from marvell_arb import universe, config

p = universe.write_universe()
df = universe.load_universe(p)
print(f"wrote {p} ({len(df)} deals)")
print(df.outcome.value_counts().to_string())
print(df.consideration_type.value_counts().to_string())
