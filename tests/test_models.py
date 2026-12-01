import subprocess, sys, json; from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from marvell_arb import config, models as M, features as F


def test_training_script_end_to_end_and_predictions_file():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "09_train_models.py")], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    p = pd.read_csv(config.PROCESSED_DIR / "model_predictions.csv")
    assert len(p) == 37 and p.deal_id.is_unique
    lab = p[p.outcome != "active"]
    for c in ["p_complete_logit_loo", "p_complete_lgbm_loo", "tte_median_days_loo"]:
        assert lab[c].notna().all() and ((lab[c] >= 0)).all()
    assert lab.p_complete_logit_loo.between(0, 1).all() and lab.p_complete_lgbm_loo.between(0, 1).all()
    live = p[p.outcome == "active"].iloc[0]
    assert live.deal_id == "MRVL_LITE_2026" and 0 < live.p_complete_mean_live < 1 and live.tte_remaining_median_days > 0
    # live row carries no out-of-sample claim; labeled rows carry no live (in-sample) prediction
    assert pd.isna(live.p_complete_logit_loo) and lab.p_complete_mean_live.isna().all()
    m = json.load(open(ROOT / "reports" / "model_metrics.json"))
    assert m["n_labeled"] == 36 and "loo" in m and "walk_forward" in m
    for f in ["reports/shap_summary.png", "reports/calibration_reliability.png", "reports/feature_importance.csv",
              "reports/ablation_loo.csv", "models/outcome_lgbm.pkl", "models/tte_weibull_aft.pkl"]:
        assert (ROOT / f).exists(), f


def test_model_features_have_no_labels_or_survivorship_group():
    df = pd.read_csv(config.PROCESSED_DIR / "deal_features.csv")
    feats, _ = M.select_model_features(df)
    assert feats and not set(feats) & set(F.LABEL_COLS + F.META_COLS)
    assert not [c for c in feats if F.FEATURE_REGISTRY[c][0] == "target_market_EXCLUDED"]


def test_walk_forward_is_purged():
    df = pd.read_csv(config.PROCESSED_DIR / "deal_features.csv")
    lab = df[df.event_observed == 1]
    feats, _ = M.select_model_features(df)
    w = M.walk_forward_predict("logit", lab, feats)
    # earliest deals cannot be predicted (not enough resolved history at their eval date)
    first = lab.sort_values("announce_date").index[:5]
    assert w[first].isna().all() and w.notna().sum() > 10
