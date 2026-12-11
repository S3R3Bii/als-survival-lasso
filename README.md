# Can baseline blood tests improve risk ranking in ALS trials?

A trial designer may want to balance enrollment groups by how soon participants are likely to reach a serious endpoint. In this public ALS cohort, adding two serum markers improved the model’s ability to rank those times. Among **74 held-out participants**, concordance rose from **0.650 to 0.738** compared with the same LASSO method using clinical measures alone. The paired difference was **+0.088** (95% bootstrap interval **+0.011 to +0.169**). A single probability estimated from the training cohort still had the lowest prediction error at 12 months. The evidence supports testing the markers for **trial stratification in a second cohort**. Individual prognosis would require separate validation of the predicted probabilities. [Public data and codebook](https://doi.org/10.5061/dryad.ttdz08ktb) · [Results](results/concordance.csv)

![Held-out model comparison. Adding serum raised concordance from 0.650 to 0.738. The training cohort average had the lowest 12-month prediction error.](figures/model-performance.png)

[Download the performance figure as a vector PDF](figures/model-performance.pdf)

## Who was followed, and for what?

Benatar and colleagues deposited baseline clinical records, repeated blood measurements, and follow-up for 260 people with motor neuron disorders. **229** had an ALS diagnosis. We kept **220** with positive time from enrollment to an endpoint or censoring. Nine records had no prospective follow-up time in the released file: two endpoints before baseline, one at baseline, and six people censored at baseline. There were **83 events** among the 220 eligible participants. The training set contained 146 people and 55 events. The other 74 people and 28 events were reserved for evaluation. [Original study](https://doi.org/10.1212/WNL.0000000000009559) · [Cohort accounting](results/cohort.json)

The clock starts at the baseline visit. An **event** is the first occurrence of permanent assisted ventilation (at least 22 hours a day of noninvasive ventilation), tracheostomy, or death. **Censoring** means that the person’s later outcome is unknown. Such participants contribute information through withdrawal or their last recorded visit, as specified in the codebook. The combined endpoint does not identify which component accounts for the observed ranking. [Source codebook and files](https://zenodo.org/records/3859988)

## What did the blood tests add?

The simple clinical reference uses age, current ability to perform daily activities, and the estimated rate of functional loss before enrollment. The clinical LASSO also has recorded sex, bulbar onset (symptoms beginning in muscles used for speaking or swallowing), and time since first symptoms. The serum LASSO adds baseline blood concentrations of neurofilament light chain (NfL) and phosphorylated neurofilament heavy chain (pNfH). All three models were evaluated on exactly the same people. [Analysis plan](DESIGN.md) · [Biomarker study](https://pubmed.ncbi.nlm.nih.gov/32385188/)

| Model | Held-out concordance (95% interval) | 12-month Brier score ↓ |
|---|---:|---:|
| Clinical + serum LASSO | 0.738 (0.645–0.829) | 0.129 |
| Clinical-only LASSO | 0.650 (0.562–0.737) | 0.135 |
| Three-measure clinical reference | 0.670 (0.573–0.757) | 0.138 |
| One probability for everyone, from training follow-up | All scores tied | **0.123** |

**Ranking.** Among 1,077 comparable test-set pairs, concordance measures how often the higher predicted risk belongs to the participant who reached the endpoint earlier. Ties receive half credit. The comparison with the three-measure reference was less conclusive than the matched LASSO comparison: **+0.068** with a paired 95% interval from **−0.016 to +0.162**. These intervals resample held-out participants and hold the training fits fixed. They do not capture variation from choosing a different training cohort. [Concordance and paired intervals](results/concordance.csv) · [Independent pair-count verification](src/verify.py)

**Probability at 12 months.** The Brier score measures squared probability error and adjusts for incomplete follow-up. Lower is better. By month 12, ten test participants had reached the endpoint, 19 had been censored, and 45 were observed beyond the horizon. The cohort-average prediction scored **0.123** versus **0.129** for the serum model. Predicting which of two people will reach an endpoint sooner is a different task from assigning an accurate probability by a specific date. The cohort average won the latter comparison on this split. [Brier scores](results/brier_12_month.csv) · [Follow-up counts](results/cohort.json)

## How LASSO treated the predictors

A Cox model assigns a relative risk score from baseline measurements. LASSO penalizes the absolute size of its coefficients. A strong enough penalty sets some to zero. Here, five-fold validation within the training data favored a weak penalty for the serum model (**0.00354**), retaining **all eight** predictors. The clinical-only model selected the weakest value on its tested grid. Median imputation, standardization, penalty selection, and the threshold for the survival plot used training data only. [Tuning results](results/tuning.csv) · [Penalized Cox method](https://scikit-survival.readthedocs.io/en/stable/user_guide/coxnet.html)

![Coefficient paths show features entering as the penalty weakens. At the selected penalty all eight coefficients are nonzero, with serum NfL the largest on the standardized scale.](figures/lasso-coefficients.png)

NfL had the largest standardized coefficient in the fitted model. The negative pNfH coefficient describes its association **conditional on NfL and the clinical variables**. The experiment tested the markers as a pair, so it cannot establish the value of ordering pNfH separately or a protective effect. [Coefficient table](results/coefficients.csv) · [Vector figure](figures/lasso-coefficients.pdf)

## What the survival curves show

The training median score split the test participants into 32 lower-score and 42 higher-score people. At 12 months, estimated event-free survival was **93%** in the lower-score group (pointwise 95% interval **75%–98%**) and **77%** in the higher-score group (**59%–88%**). The Kaplan–Meier curves use observed event times and allow follow-up to end early. By 24 months, only four higher-score participants remained at risk, making the right-hand tail particularly uncertain. [Curve estimates](results/survival_curves.csv) · [Numbers at risk](results/at_risk.csv)

![Kaplan–Meier curves from baseline with pointwise 95% bands and counts at risk. The higher-score group reached the combined endpoint earlier, with substantial uncertainty late in follow-up.](figures/event-free-survival.png)

[Download the survival figure as a vector PDF](figures/event-free-survival.pdf)

## What would change the decision?

Before using serum measurements to stratify a trial, evaluate the fixed model in independently enrolled participants using comparable assays and the same endpoint. Check the incremental ranking gain against both clinical comparators and compare predicted with observed probabilities over time. The current analysis has one internal split, 28 test events, and no information on the cost of collecting or processing the assays. Harrell’s concordance can depend on the amount of censoring. The survival estimates also depend on censoring being sufficiently independent of future outcomes, and the Cox model assumes proportional hazards. Those assumptions may differ in another setting. [Study methods and limitations](https://escholarship.org/content/qt19t664pd/qt19t664pd.pdf) · [Analysis choices](DESIGN.md)

## Reproduce the experiment

Use Python 3.11 in a virtual environment. From the repository root, run:

```sh
python -m pip install -r requirements.txt
python src/source.py
python src/analyze.py --offline
python src/verify.py
python src/figures.py
```

The downloader verifies the SHA-256 hashes of the person file, visit file, and codebook. The analysis reads baseline measurements, fits the prespecified comparison, and regenerates the aggregate [results](results/) and [figures](figures/). The verifier independently counts eligible participants with SQL, enumerates comparable pairs and their bootstrap weights, reconstructs survival probabilities from training risk sets, and cross-checks the Brier scores and observed survival curves. Source files stay in the ignored local cache. [Pinned data release, CC0](https://zenodo.org/records/3859988) · [Analysis plan](DESIGN.md)

**Credit.** The CReATe Consortium and the study participants made this analysis possible. The original publication is Benatar et al., *Validation of serum neurofilaments as prognostic and potential pharmacodynamic biomarkers for ALS* (2020). The model comparison and figures in this repository are a secondary analysis of that public release. [Publication](https://pubmed.ncbi.nlm.nih.gov/32385188/) · [Data citation](https://doi.org/10.5061/dryad.ttdz08ktb)
