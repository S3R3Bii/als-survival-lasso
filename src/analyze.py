"""Run the prespecified experiment and write only aggregate results."""
import argparse
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sksurv.linear_model import CoxPHSurvivalAnalysis, CoxnetSurvivalAnalysis
from sksurv.metrics import concordance_index_censored
from sksurv.nonparametric import CensoringDistributionEstimator, kaplan_meier_estimator
from sksurv.util import Surv

from cohort import MODELS, assemble
from source import ROOT, prepare

SEED = 2026
GRID = np.geomspace(0.32, 0.0025, 15)
HORIZON = 12.0
OUT = ROOT / "results"


def write(name, rows):
    pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False, float_format="%.10g", lineterminator="\n")


def concord(y, score):
    return concordance_index_censored(y["event"], y["time"], score)[0]


def transform(train, other):
    prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    return prep.fit_transform(train), prep.transform(other)


def penalized(x, y, alpha, baseline=False):
    model = CoxnetSurvivalAnalysis(alphas=[alpha], l1_ratio=1.0, fit_baseline_model=baseline,
                                   max_iter=100000, tol=1e-8)
    # Null models at a sufficiently strong penalty are intentional comparisons (C = 0.5).
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="all coefficients are zero.*", category=UserWarning)
        return model.fit(x, y)


def tune(x, y, label, records):
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = []
    for fit, val in folds.split(x, y["event"]):
        a, b = transform(x.iloc[fit], x.iloc[val])
        scores.append([concord(y[val], penalized(a, y[fit], alpha).predict(b)) for alpha in GRID])
    means = np.mean(scores, axis=0)
    best = np.flatnonzero(np.isclose(means, means.max(), rtol=0, atol=1e-12))[0]
    for j, alpha in enumerate(GRID):
        records.append({"model": label, "penalty": alpha, "mean_fold_c": means[j], "chosen": j == best})
    return GRID[best]


def brier12(train, test, survival):
    censor = CensoringDistributionEstimator().fit(train)
    event_by = test["event"] & (test["time"] <= HORIZON)
    beyond = test["time"] > HORIZON
    errors = np.zeros(len(test))
    errors[event_by] = survival[event_by] ** 2 / censor.predict_proba(test["time"][event_by])
    errors[beyond] = (1 - survival[beyond]) ** 2 / censor.predict_proba([HORIZON])[0]
    return float(errors.mean())


def survival_groups(train_scores, test_scores, test):
    cut = np.median(train_scores)
    curves, counts = [], []
    for label, selected in [("Lower model score", test_scores < cut), ("Higher model score", test_scores >= cut)]:
        y = test[selected]
        times, prob, bounds = kaplan_meier_estimator(y["event"], y["time"], conf_type="log-log")
        # The plotted window is fixed at 24 months. Retain change points and a common origin.
        event_times = np.unique(y["time"][y["event"] & (y["time"] <= 24)])
        window_end = min(24, y["time"].max())
        for t in np.unique(np.r_[0, event_times, window_end]):
            i = np.searchsorted(times, t, side="right") - 1
            s, lo, hi = (prob[i], bounds[0, i], bounds[1, i]) if i >= 0 else (1, 1, 1)
            curves.append({"group": label, "month": t, "event_free": s, "lower": lo, "upper": hi})
        for month in (0, 6, 12, 18, 24):
            counts.append({"group": label, "month": month, "at_risk": int((y["time"] >= month).sum())})
    write("survival_curves", curves)
    write("at_risk", counts)


def experiment(offline=False):
    prepare(offline)
    OUT.mkdir(exist_ok=True)
    x, event, time, flow = assemble()
    y = Surv.from_arrays(event, time)
    fit, test = train_test_split(np.arange(len(x)), stratify=event, test_size=1/3, random_state=SEED)
    train_y, test_y = y[fit], y[test]
    for name, ix in [("training", fit), ("test", test)]:
        flow.update({f"{name}_people": len(ix), f"{name}_events": int(event[ix].sum())})
    flow.update(test_events_by_12=int((test_y["event"] & (test_y["time"] <= HORIZON)).sum()),
                test_censored_by_12=int((~test_y["event"] & (test_y["time"] <= HORIZON)).sum()),
                test_observed_past_12=int((test_y["time"] > HORIZON).sum()))
    (OUT / "cohort.json").write_text(json.dumps(flow, indent=2) + "\n", encoding="utf-8", newline="\n")
    missing = pd.DataFrame({"feature": x.columns, "training_missing": x.iloc[fit].isna().sum().to_numpy(),
                            "test_missing": x.iloc[test].isna().sum().to_numpy()})
    write("missingness", missing)
    models, tuning, coefficients, paths = list(MODELS), [], [], []
    risk, brier = {}, {}
    for label, features in MODELS.items():
        a, b = transform(x[features].iloc[fit], x[features].iloc[test])
        if label == "Clinical reference":
            model = CoxPHSurvivalAnalysis(ties="breslow").fit(a, train_y)
            coef = model.coef_
        else:
            alpha = tune(x[features].iloc[fit], train_y, label, tuning)
            model = penalized(a, train_y, alpha, baseline=True)
            coef = model.coef_[:, 0]
            if label == models[-1]:
                for strength in GRID:
                    values = penalized(a, train_y, strength).coef_[:, 0]
                    paths.extend({"penalty": strength, "feature": f, "coefficient": c}
                                 for f, c in zip(features, values))
                survival_groups(model.predict(a), model.predict(b), test_y)
        risk[label] = model.predict(b)
        brier[label] = brier12(train_y, test_y, np.array([fn(HORIZON) for fn in model.predict_survival_function(b)]))
        coefficients.extend({"model": label, "feature": f, "coefficient_per_sd": c}
                            for f, c in zip(features, coef))
    train_times, train_km = kaplan_meier_estimator(train_y["event"], train_y["time"])
    s12 = train_km[np.searchsorted(train_times, HORIZON, side="right") - 1]
    brier["Training Kaplan-Meier"] = brier12(train_y, test_y, np.full(len(test), s12))
    write("brier_12_month", [{"model": label, "brier_score": score} for label, score in brier.items()])
    estimates = np.array([concord(test_y, risk[k]) for k in models])
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(2000):
        ix = rng.integers(0, len(test), len(test))
        draws.append([concord(test_y[ix], risk[k][ix]) for k in models])
    draws = np.array(draws)
    metrics = []
    for i, label in enumerate(models):
        low, high = np.quantile(draws[:, i], [.025, .975])
        metrics.append({"measure": label, "estimate": estimates[i], "lower": low, "upper": high})
    for i in (1, 0):
        low, high = np.quantile(draws[:, 2] - draws[:, i], [.025, .975])
        metrics.append({"measure": "Serum LASSO minus " + models[i], "estimate": estimates[2] - estimates[i],
                        "lower": low, "upper": high})
    write("concordance", metrics)
    write("tuning", tuning)
    write("coefficients", coefficients)
    write("coefficient_path", paths)
    return test_y, risk


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    experiment(parser.parse_args().offline)
    print("Wrote aggregate results to results/.")
