#!/usr/bin/env python3
"""Pull the configured FRED series -> data/macro/{macro_series_master,macro_observations}.csv.

Keyless => latest-revised values + conservative availability lag (see marvell_arb/sources/macro.py).
"""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
from marvell_arb import config
from marvell_arb.io_utils import write_csv
from marvell_arb.sources import macro

http = macro.fred_session()
master, obs_all = [], []
for sid, (fam, desc, freq, lag) in config.FRED_SERIES.items():
    try:
        raw, meta = macro.fetch_series_latest(http, sid, config.MACRO_START)
    except Exception as e:
        print(f"FAIL {sid}: {e}"); continue
    o = macro.to_observations(raw, sid, lag, meta["retrieved_at"])
    valid = o.dropna(subset=["value"])
    master.append(dict(series_id=sid, family=fam, description=desc, frequency=freq, conservative_lag_days=lag,
                       first_observation=valid.observation_date.min(), last_observation=valid.observation_date.max(),
                       n_obs=len(valid), n_missing=int(o.value.isna().sum()),
                       vintage_mode="latest_revised_with_conservative_lag", source_url=meta["url"],
                       retrieved_at=meta["retrieved_at"]))
    obs_all.append(o)
    print(f"ok {sid:14s} n={len(valid):6d} {valid.observation_date.min()}..{valid.observation_date.max()}", flush=True)
write_csv(pd.DataFrame(master), config.MACRO_MASTER_CSV, "macro_series_master")
write_csv(pd.concat(obs_all, ignore_index=True), config.MACRO_OBS_CSV, "macro_observations")
print(f"{len(master)}/{len(config.FRED_SERIES)} series; {sum(map(len, obs_all))} observation rows")
