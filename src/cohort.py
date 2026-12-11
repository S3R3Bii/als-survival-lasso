"""Construct a one-row-per-person cohort using only information available at enrollment."""
import numpy as np
import pandas as pd

from source import CACHE

REFERENCE = ["age", "function", "progression"]
CLINICAL = [*REFERENCE, "male", "bulbar", "onset_years"]
SERUM = [*CLINICAL, "log2_nfl", "log2_pnfh"]
MODELS = {"Clinical reference": REFERENCE, "Clinical LASSO": CLINICAL, "Clinical + serum LASSO": SERUM}
LABELS = {"age": "Age", "function": "Functional score", "progression": "Prior functional loss / month",
          "male": "Recorded male sex", "bulbar": "Bulbar onset", "onset_years": "Time since onset",
          "log2_nfl": "Serum NfL", "log2_pnfh": "Serum pNfH"}


def assemble():
    people = pd.read_csv(CACHE / "person.csv")
    visits = pd.read_csv(CACHE / "visit.csv")
    als = people.loc[people.Dx.eq("ALS")].copy()
    if not people.PID.is_unique or als[["Surv_mo", "EndPt"]].isna().any().any():
        raise ValueError("Participant identity or ALS outcome incomplete")
    if not als.EndPt.isin([0, 1]).all():
        raise ValueError("Unrecognized endpoint")
    baseline = visits.loc[visits.VisitNum.eq(1)].copy()
    if not baseline.FUdur_mo.eq(0).all():
        raise ValueError("Visit 1 includes non-baseline observations")
    cohort = als.loc[als.Surv_mo.gt(0)].merge(baseline, on="PID", how="left", validate="one_to_one")
    x = pd.DataFrame({"age": cohort.V1_Age, "function": cohort.V1_FRS,
                      "progression": cohort.V1_delFRS, "male": cohort.Sex.map({"Male": 1, "Female": 0}),
                      "bulbar": cohort.BulbarOs, "onset_years": cohort.OsV1_yr})
    for analyte, prefix in [("log2_nfl", "NFL"), ("log2_pnfh", "NFH")]:
        assays = cohort[[f"{prefix}_S_SM1", f"{prefix}_S_SM2"]]
        if (assays <= 0).any().any():
            raise ValueError("Cannot take log of a non-positive assay")
        x[analyte] = np.log2(assays.mean(axis=1))
    flow = {"archive_people": len(people), "archive_visits": len(visits), "als_people": len(als),
            "other_diagnoses": len(people) - len(als),
            "negative_time_events": int(((als.Surv_mo < 0) & als.EndPt.eq(1)).sum()),
            "negative_time_censored": int(((als.Surv_mo < 0) & als.EndPt.eq(0)).sum()),
            "zero_time_events": int(((als.Surv_mo == 0) & als.EndPt.eq(1)).sum()),
            "zero_time_censored": int(((als.Surv_mo == 0) & als.EndPt.eq(0)).sum()),
            "eligible": len(cohort), "eligible_events": int(cohort.EndPt.sum())}
    return x, cohort.EndPt.to_numpy(bool), cohort.Surv_mo.to_numpy(float), flow
