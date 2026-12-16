# Can baseline blood tests improve risk ranking in ALS trials?

Two blood markers helped distinguish which participants reached a serious clinical endpoint sooner. On the same 74 held-out participants, adding the markers to a clinical model raised concordance **from 0.650 to 0.738**. The next step for a trial team is to test that gain in a second cohort before using the markers to balance enrollment groups.

![Held-out model comparison. Adding serum raised concordance from 0.650 to 0.738. The training cohort average had the lowest 12-month prediction error.](figures/model-performance.png)

*The blood tests improved the ordering of participants by risk. For the probability of an event within 12 months, a single estimate for everyone had the smallest error.* [Download the performance figure as a vector PDF](figures/model-performance.pdf)

## What did the blood tests add?

All three models used information available at enrollment. The simplest used age, ability to perform daily activities and the estimated rate of functional loss since symptoms began. The clinical LASSO model added sex, time since first symptoms and whether symptoms began in the muscles used for speaking or swallowing. The serum model added two blood measurements to those same six clinical predictors.

| Baseline information | Concordance, higher is better (95% interval) | 12-month Brier score, lower is better |
|---|---:|---:|
| Six clinical measures plus serum markers | 0.738 (0.645–0.829) | 0.129 |
| Six clinical measures | 0.650 (0.562–0.737) | 0.135 |
| Three-measure clinical reference | 0.670 (0.573–0.757) | 0.138 |
| One probability from the training cohort | Everyone tied | **0.123** |

Concordance asks how often the participant with the higher risk score reached the endpoint first. The test set yielded 1,077 comparable pairs. Tied predictions receive half credit.

The two LASSO models used the same fitting procedure, so their difference measures what the pair of blood tests added. The gain was 0.088 (paired 95% bootstrap interval 0.011 to 0.169). Against the simpler reference the gain was 0.068, and the interval included zero (−0.016 to 0.162). A trial team already using the simpler score has less certain evidence for switching. [Concordance and paired intervals](results/concordance.csv) · [Independent pair-count verification](src/verify.py)

## Why did the cohort average win at 12 months?

Ordering two participants correctly says little about whether either person’s predicted probability is close to the observed event rate. The Brier score measures squared probability error, with an adjustment for incomplete follow-up.

By 12 months, 10 test participants had reached the endpoint, 45 had follow-up beyond that date and 19 had left observation without a recorded event. The training cohort’s common probability scored 0.123, compared with 0.129 for the serum model. This split supports further work on risk grouping. It provides little reason to prefer the serum model for individual probability estimates. [Brier scores](results/brier_12_month.csv) · [Follow-up counts](results/cohort.json)

## Who was followed, and for what?

This secondary analysis uses the public CReATe Consortium release from Benatar and colleagues. Of 260 participants with motor neuron disorders, 229 had amyotrophic lateral sclerosis (ALS). Nine lacked positive follow-up time. Two reached the endpoint before baseline, one at baseline and six had observation end at baseline. The 220 eligible participants had 83 events. Training included 146 people and 55 events, leaving 74 people and 28 events for testing. [Cohort accounting](results/cohort.json) · [Public data and codebook](https://doi.org/10.5061/dryad.ttdz08ktb)

Follow-up starts at enrollment and ends at permanent assisted ventilation, tracheostomy or death, whichever occurs first. Permanent assisted ventilation includes noninvasive ventilation for at least 22 hours a day. If follow-up ends first, the participant contributes time until withdrawal or the last visit. This is called censoring. Combining the events prevents attributing the gain to any one component. [Source codebook and files](https://zenodo.org/records/3859988)

<details>
<summary>How LASSO treated the predictors</summary>

<a id="how-lasso-treated-the-predictors"></a>

The participant split preserved the proportion with recorded events (seed 2026). A Cox model uses the timing of events while allowing follow-up to end early. LASSO shrinks coefficients and can remove predictors. Five training folds compared 15 penalties from 0.32 to 0.0025. Median imputation and standardization were fitted anew within each fold. [Analysis plan](DESIGN.md) · [Missing measurements](results/missingness.csv) · [Penalized Cox method](https://scikit-survival.readthedocs.io/en/stable/user_guide/coxnet.html)

![Coefficient paths show features entering as the penalty weakens. At the selected penalty all eight coefficients are nonzero, with serum NfL the largest on the standardized scale.](figures/lasso-coefficients.png)

*All eight predictors remained in the serum model at its selected penalty of 0.00354. The clinical model selected the weakest penalty tested, 0.0025.* [Tuning results](results/tuning.csv) · [Vector figure](figures/lasso-coefficients.pdf)

Serum neurofilament light chain (NfL) had the largest standardized coefficient. The negative coefficient for phosphorylated neurofilament heavy chain (pNfH) is conditional on NfL and the other predictors. It cannot establish a protective effect or the benefit of ordering pNfH separately. [Coefficient table](results/coefficients.csv)

</details>

<details>
<summary>What the survival curves show</summary>

<a id="what-the-survival-curves-show"></a>

![Kaplan–Meier curves from baseline with pointwise 95% bands and counts at risk. The higher-score group reached the combined endpoint earlier, with substantial uncertainty late in follow-up.](figures/event-free-survival.png)

*The training median divided the test set into 32 lower-score and 42 higher-score participants. Only four higher-score participants remained at risk at 24 months, so the tail of that curve is particularly uncertain.*

Kaplan–Meier estimates of event-free survival at 12 months were 93% in the lower-score group (pointwise 95% interval 75%–98%) and 77% in the higher-score group (59%–88%). These estimates use observed event times and account for censoring. [Curve estimates](results/survival_curves.csv) · [Numbers at risk](results/at_risk.csv) · [Download the survival figure as a vector PDF](figures/event-free-survival.pdf)

</details>

## What would change the decision?

Evaluate the fixed models on comparable assays and the same endpoint in a separately enrolled cohort. Compare ranking against both clinical alternatives and check predicted probabilities against observed outcomes. Assay costs were unavailable.

The intervals resample held-out participants with the training fits fixed. They omit variation from training on a different cohort. Concordance can depend on censoring. The survival estimates rely on sufficiently independent censoring, and the Cox model assumes proportional hazards. [Study methods and limitations](https://escholarship.org/content/qt19t664pd/qt19t664pd.pdf)

## Reproduce the experiment

Use Python 3.11 in a fresh environment at the repository root.

```sh
python -m pip install -r requirements.txt
python src/source.py
python src/analyze.py --offline
python src/verify.py
python src/figures.py
```

The downloader checks SHA-256 hashes for the participant file, visit file and codebook. Source records stay in the ignored cache. The verifier checks the cohort with SQL, recounts comparable pairs and checks bootstrap weights, and reconstructs survival probabilities and Brier scores. Inspect the [results](results/) and [figures](figures/).

Data and study credit belong to the participants, the CReATe Consortium and Benatar et al., *Validation of serum neurofilaments as prognostic and potential pharmacodynamic biomarkers for ALS* (2020). [Original study](https://doi.org/10.1212/WNL.0000000000009559) · [Biomarker study](https://pubmed.ncbi.nlm.nih.gov/32385188/) · [Pinned data release, CC0](https://zenodo.org/records/3859988)
