"""Phase 5 model utilities: outcome classifiers, honest validation (LOO + purged walk-forward), time-to-event."""
from __future__ import annotations
import warnings
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
from . import features as F

SEED = 7
REDUNDANT = {"cons_cash", "cons_stock", "cons_mixed"}  # has_cash/has_stock carry the same info


def select_model_features(df):
    """Label-free selection rule (uses only feature columns): registry minus survivorship-biased group,
    minus redundant one-hots, minus >50% missing, minus binary columns with <3 ones/zeros."""
    keep, dropped = [], {}
    for c in F.feature_cols(include_excluded=False):
        x = df[c]
        if c in REDUNDANT: dropped[c] = "redundant_onehot"; continue
        if x.isna().mean() > 0.5: dropped[c] = f"missing_{x.isna().mean():.0%}"; continue
        if set(x.dropna().unique()) <= {0, 1, 0.0, 1.0} and min((x == 1).sum(), (x == 0).sum()) < 3:
            dropped[c] = "binary_too_rare"; continue
        keep.append(c)
    return keep, dropped


def group_of(c):
    g = F.FEATURE_REGISTRY[c][0]
    return "macro" if g == "macro" else ("market" if g == "acquirer_market" else "structure")


def make_logit():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=0.3, max_iter=2000, random_state=SEED))

def make_lgbm():
    return lgb.LGBMClassifier(n_estimators=80, learning_rate=0.05, num_leaves=4, max_depth=2,
                              min_child_samples=3, min_data_in_bin=1, min_split_gain=0.0, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, random_state=SEED,
                              verbose=-1, n_jobs=1)

MODELS = {"logit": make_logit, "lgbm": make_lgbm}


def _fit_predict(name, Xtr, ytr, Xte):
    ytr = pd.Series(np.asarray(ytr))
    if ytr.nunique() < 2:
        return np.full(len(Xte), ytr.mean())
    m = MODELS[name]()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(Xtr, ytr)
        return m.predict_proba(Xte)[:, 1]


def loo_predict(name, X, y, groups=None):
    """Leave-one-out; if `groups` is given, leave out the whole group of deal i (e.g. all deals by the same acquirer)."""
    X = np.asarray(X, float); y = pd.Series(np.asarray(y))
    g = None if groups is None else np.asarray(groups)
    p = np.zeros(len(y))
    for i in range(len(y)):
        tr = np.arange(len(y)) != i if g is None else g != g[i]
        p[i] = _fit_predict(name, X[tr], y[tr], X[[i]])[0]
    return p


def prior_loo(y, groups=None):
    g = None if groups is None else np.asarray(groups)
    return np.array([np.delete(y.values, i).mean() if g is None else y.values[g != g[i]].mean() for i in range(len(y))])


def walk_forward_predict(name, lab, feats, min_train=8, min_per_class=2):
    """Strict time-ordered, label-purged expanding window. For test deal i (ordered by announce date), train only on deals
    whose resolution_date <= eval_date_i (their label was publicly known at the prediction time). Returns Series (NaN where
    the purged training set is too small / single-class)."""
    lab = lab.sort_values("announce_date")
    out = pd.Series(np.nan, index=lab.index)
    for i, r in lab.iterrows():
        tr = lab[pd.to_datetime(lab.resolution_date) <= pd.Timestamp(r.eval_date)]
        y = tr.outcome_label
        if len(tr) < min_train or min((y == 1).sum(), (y == 0).sum()) < min_per_class:
            continue
        out[i] = _fit_predict(name, tr[feats].values.astype(float), y.reset_index(drop=True),
                              lab.loc[[i], feats].values.astype(float))[0]
    return out


def metrics(y, p, prior=None):
    y = np.asarray(y); p = np.asarray(p, float)
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    m = {"n": int(len(y)), "auc": float(roc_auc_score(y, p)) if len(set(y)) > 1 else np.nan,
         "brier": float(brier_score_loss(y, p)), "logloss": float(log_loss(y, pc, labels=[0, 1]))}
    return m


def bootstrap_ci(y, p, n=1000, seed=SEED):
    rng = np.random.default_rng(seed); y = np.asarray(y); p = np.asarray(p)
    a, b = [], []
    for _ in range(n):
        ix = rng.integers(0, len(y), len(y))
        if len(set(y[ix])) < 2: continue
        a.append(roc_auc_score(y[ix], p[ix])); b.append(brier_score_loss(y[ix], p[ix]))
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {"auc_ci95": q(a), "brier_ci95": q(b)}


def calibrate_loo(y, p):
    """Leave-one-out Platt & isotonic: calibrator fit on the OTHER deals' out-of-sample predictions.
    (Mild optimism remains: those predictions came from models that had seen the held-out deal.)"""
    y = np.asarray(y); p = np.asarray(p)
    lg = lambda v: np.log(np.clip(v, 1e-6, 1 - 1e-6) / (1 - np.clip(v, 1e-6, 1 - 1e-6)))[:, None]
    platt, iso = np.zeros(len(y)), np.zeros(len(y))
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        pl = LogisticRegression(C=1e6, max_iter=1000).fit(lg(p[tr]), y[tr])
        platt[i] = pl.predict_proba(lg(p[[i]]))[0, 1]
        iso[i] = IsotonicRegression(out_of_bounds="clip", y_min=0.02, y_max=0.98).fit(p[tr], y[tr]).predict(p[[i]])[0]
    return platt, iso


def reliability(y, p, bins=4):
    d = pd.DataFrame({"y": y, "p": p})
    d["bin"] = pd.qcut(d.p.rank(method="first"), bins, labels=False)
    return d.groupby("bin").agg(n=("y", "size"), mean_pred=("p", "mean"), frac_completed=("y", "mean")).reset_index()


# ---------------------------------------------------------------- time to event
TTE_FEATS = ["has_stock_component", "same_sector", "cross_border", "target_public", "acq_vol_60d", "macro_VIXCLS"]
GRID = np.arange(1, 3651)

def _tte_fit(train, feats, penalizer=0.5):
    from lifelines import WeibullAFTFitter
    med = train[feats].median()
    mu, sd = train[feats].fillna(med).mean(), train[feats].fillna(med).std(ddof=0).replace(0, 1)
    Z = ((train[feats].fillna(med) - mu) / sd).assign(T=train.time_to_resolution_days.values, E=train.event_observed.values)
    m = WeibullAFTFitter(penalizer=penalizer)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(Z, "T", "E")
    return {"model": m, "med": med, "mu": mu, "sd": sd, "feats": feats}

def _tte_predict(fit, rows, elapsed=None):
    """Survival-curve based summaries: total time distribution, or conditional on surviving `elapsed` days."""
    Z = (rows[fit["feats"]].fillna(fit["med"]) - fit["mu"]) / fit["sd"]
    S = fit["model"].predict_survival_function(Z, times=GRID).values  # (grid, n)
    res = []
    for k in range(S.shape[1]):
        s = S[:, k]
        t0 = 0 if elapsed is None else elapsed[k]
        s0 = 1.0 if t0 == 0 else s[GRID <= t0][-1]
        c = np.clip(s[GRID > t0] / s0, 0, 1); g = GRID[GRID > t0]
        q = lambda a: float(g[np.argmax(c <= a)] if (c <= a).any() else np.nan)
        mean = float(np.trapezoid(c, g) + t0) if t0 == 0 else float(np.trapezoid(c, g) + t0)
        res.append({"expected_days": mean, "median_days": q(0.5), "p10_days": q(0.9), "p90_days": q(0.1)})
    return pd.DataFrame(res)

def tte_loo(df, feats=TTE_FEATS):
    """LOO over RESOLVED deals (active stays in every training set as a censored record)."""
    out = []
    for i in df.index[df.event_observed == 1]:
        fit = _tte_fit(df.drop(index=i), feats)
        r = _tte_predict(fit, df.loc[[i]]); r.index = [i]; out.append(r)
    return pd.concat(out)
