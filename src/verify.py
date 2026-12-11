"""Cross-check published statistics without fitting the models again."""
import json
import sqlite3

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sksurv.metrics import brier_score
from sksurv.util import Surv

from cohort import MODELS, assemble
from source import CACHE, ROOT, prepare

OUT = ROOT / "results"


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-8)


def main():
    prepare(offline=True)
    flow = json.loads((OUT / "cohort.json").read_text())
    with sqlite3.connect(":memory:") as db:
        pd.read_csv(CACHE / "person.csv").to_sql("people", db, index=False)
        total, distinct, events = db.execute(
            "SELECT count(*), count(DISTINCT PID), sum(EndPt) FROM people "
            "WHERE Dx='ALS' AND Surv_mo>0"
        ).fetchone()
        assert (total, distinct, events) == (flow["eligible"], flow["eligible"], flow["eligible_events"])
    x, event, time, _ = assemble()
    fit, test = train_test_split(np.arange(total), test_size=1/3, stratify=event, random_state=2026)
    assert not set(fit).intersection(test)
    assert (len(test), event[test].sum()) == (flow["test_people"], flow["test_events"])
    coefs = pd.read_csv(OUT / "coefficients.csv")
    points = pd.read_csv(OUT / "concordance.csv").set_index("measure")
    brier = pd.read_csv(OUT / "brier_12_month.csv").set_index("model")
    train_y = Surv.from_arrays(event[fit], time[fit])
    # Capping observations past 12 at 13 preserves their 12-month status and avoids
    # asking the reference library for censoring weights past its training support.
    eval_y = Surv.from_arrays(event[test] & (time[test] <= 12), np.minimum(time[test], 13))
    observed, t = event[test], time[test]
    comparable = observed[:, None] & ((t[:, None] < t) | ((t[:, None] == t) & ~observed))
    weights = np.random.default_rng(2026).integers(0, len(test), size=(2000, len(test)))
    multiplicity = np.stack([np.bincount(row, minlength=len(test)) for row in weights])

    def pair_counts(matrix):
        return (multiplicity * (multiplicity @ matrix)).sum(axis=1)

    denominators = pair_counts(comparable.astype(int))
    assert np.all(denominators > 0)
    results, draws = {}, {}
    for label, cols in MODELS.items():
        # Reconstruct scores from the public coefficients. A shared additive offset
        # cancels in both the ranking and the Breslow survival prediction.
        data = x[cols].fillna(x[cols].iloc[fit].median()).to_numpy()
        z = (data - data[fit].mean(axis=0)) / data[fit].std(axis=0)
        beta = coefs[coefs.model.eq(label)].set_index("feature").loc[cols, "coefficient_per_sd"]
        score = z @ beta.to_numpy()
        diff = score[test][:, None] - score[test]
        correct = comparable * ((diff > 1e-8) + 0.5 * (np.abs(diff) <= 1e-8))
        results[label] = correct.sum() / comparable.sum()
        draws[label] = pair_counts(correct) / denominators
        # Reconstruct the baseline hazard from training risk sets, including tied events.
        event_times = np.unique(time[fit][event[fit] & (time[fit] <= 12)])
        base_hazard = sum(((time[fit] == u) & event[fit]).sum() / np.exp(score[fit][time[fit] >= u]).sum()
                          for u in event_times)
        prob = np.exp(-base_hazard * np.exp(score[test]))
        close(brier_score(train_y, eval_y, prob, [12])[1][0], brier.loc[label, "brier_score"])
        if label == "Clinical + serum LASSO":
            high = score[test] >= np.median(score[fit])
            counts = pd.read_csv(OUT / "at_risk.csv")
            curves = pd.read_csv(OUT / "survival_curves.csv")
            for group, flag in [("Higher model score", high), ("Lower model score", ~high)]:
                subgroup = curves[curves.group.eq(group)]
                s = 1.
                for row in subgroup.itertuples():
                    nevents = (flag & observed & (t == row.month)).sum()
                    s *= 1 - nevents / (flag & (t >= row.month)).sum()
                    close(s, row.event_free)
                    assert row.lower <= row.event_free + 1e-9 and row.upper >= row.event_free - 1e-9
                for row in counts[counts.group.eq(group)].itertuples():
                    assert (flag & (t >= row.month)).sum() == row.at_risk
    for label in ["Clinical reference", "Clinical LASSO"]:
        key = "Serum LASSO minus " + label
        results[key] = results["Clinical + serum LASSO"] - results[label]
        draws[key] = draws["Clinical + serum LASSO"] - draws[label]
    for key in results:
        close([results[key], *np.quantile(draws[key], [.025, .975])], points.loc[key].to_numpy())
    train_survival = np.prod([1 - ((time[fit] == u) & event[fit]).sum() / (time[fit] >= u).sum()
                              for u in np.unique(time[fit][event[fit] & (time[fit] <= 12)])])
    close(brier_score(train_y, eval_y, np.full(len(test), train_survival), [12])[1][0],
          brier.loc["Training Kaplan-Meier", "brier_score"])
    tuning = pd.read_csv(OUT / "tuning.csv")
    for _, rows in tuning.groupby("model"):
        chosen = rows[rows.chosen]
        assert len(chosen) == 1
        close(chosen.mean_fold_c.item(), rows.mean_fold_c.max())
    print(f"Verified SQL cohort, {int(comparable.sum())} comparable test pairs, all concordance "
          "intervals, four Brier scores, both survival curves and their risk counts.")


if __name__ == "__main__":
    main()
