# Exploratory mechanism check: where does CLEAR gain?

## Question

Do CLEAR's interval-score gains grow on datasets where PCS-UQ intervals have more heterogeneous pointwise geometry?

This is an exploratory artifact-only analysis of the partial TALENT snapshot (`942/1000` main jobs). It uses the same primary paired exclusions as the benchmark report: `mv` and `Brazilian_houses_reproduced`. After exclusions there are 97 represented datasets and 922 paired dataset-seed rows.

## Proxy and outcomes

For each dataset-seed, the primary geometry proxy is the coefficient of variation of PCS test-point widths:

```text
std_i(width_PCS,i) / mean_i(width_PCS,i)
```

This is an interval-geometry proxy, **not a pure or causal measure of response heteroskedasticity**. It can also reflect epistemic variation, center-learner behavior, and finite-sample effects.

Outcomes are paired CLEAR/PCS ratios computed within dataset-seed and then averaged within dataset. Positive `score gain` means lower interval score; positive `width reduction` means narrower mean width.

## Result

| PCS width-CV quartile | Datasets | Median CV | Mean CLEAR score gain | Median score gain | Mean width reduction | Mean coverage change |
|---|---:|---:|---:|---:|---:|---:|
| Q1, low | 25 | 0.281 | 4.82% | 3.01% | 4.81% | -0.26 pp |
| Q2 | 24 | 0.444 | 5.67% | 5.36% | 2.38% | -0.05 pp |
| Q3 | 24 | 0.636 | 6.84% | 4.48% | 0.32% | -0.36 pp |
| Q4, high | 24 | 1.336 | 8.16% | 5.71% | **-2.71%** | +0.04 pp |

The Spearman correlation between PCS width CV and CLEAR score gain is `rho=0.161` (`p=0.114`, descriptive). The analogous CLEAR+ correlation is `rho=0.186` (`p=0.068`). The mean/median PCS width ratio gives a similar signal for CLEAR+ (`rho=0.240`, descriptive `p=0.018`). These exploratory p-values are not corrected and should not be promoted as confirmatory tests.

The important pattern is not the weak global correlation. It is the decomposition: in the highest-heterogeneity quartile, CLEAR improves interval score by 8.2% **while making mean intervals 2.7% wider**. On the lowest-heterogeneity quartile, its 4.8% score gain is almost exactly a 4.8% width reduction.

## Scientific interpretation

The data reject a simplistic story that CLEAR wins merely by shrinking every interval. Its stronger gains on heterogeneous-width datasets can come from redistributing width toward difficult points or tails, sometimes widening the average interval while improving coverage placement and interval score. On more homogeneous datasets, the gain behaves more like ordinary width reduction.

This is consistent with CLEAR's intended mechanism, but it is not causal evidence: the PCS width-CV proxy mixes aleatoric and epistemic geometry, method selection is observational, and the snapshot is incomplete. A stronger follow-up would use a predeclared response-heteroskedasticity diagnostic or subgroup-conditional residual-scale target, ideally after the final SCF artifacts arrive.

## How broad is CLEAR+ beyond CLEAR?

After the same exclusions, CLEAR+ is exactly tied to CLEAR in 636/922 paired
jobs. It selects positive beta in 286 jobs spanning 44/97 datasets. Every one of
those 44 datasets has lower mean scaled width after seed averaging, but only 32
also have lower mean interval score. Across all 97 datasets the median
CLEAR+/CLEAR score ratio is exactly 1.000 and the mean is 0.9922.

The macro paper-style width gain is highly concentrated:

- `chscase_foot` alone supplies 65.2% of the total positive scaled-width gain;
- the top three datasets supply 78.9%;
- the top five supply 84.7%;
- the top ten supply 91.4%.

Thus CLEAR+ is a real but sparse extension, not a broad uniform improvement over
CLEAR. The macro width difference is dominated by a few high-leverage datasets;
CLEAR should remain the primary method-level result, with CLEAR+ reported as a
concentrated optional gain. These concentration shares use absolute differences
in the paper-style scaled-width metric, which is appropriate for decomposing its
macro average but not for claims about relative improvement on a typical
dataset.

The dominant dataset, `chscase_foot`, does not look like a corrupt single-seed
artifact. Positive beta is selected in all nine available seeds. Mean scaled
width falls from 1.746 for CLEAR to 1.182 for CLEAR+ while mean coverage is
unchanged at 0.925; PCS+ independently lands at 1.198. The dataset is simply a
high-leverage edge case: 526 rows, 301 encoded features, and response range 2.
That makes the rescue scientifically coherent but also reinforces why it should
not dominate the typical-dataset story.

## ExtraTrees source-pool sensitivity

The source-code candidate pool selected ExtraTrees in 80/942 dataset-seed jobs
across 20 datasets, although the PCS-UQ paper prose does not list ExtraTrees.
This cannot be repaired post hoc: the true no-ExtraTrees counterfactual requires
rescreening and refitting. Two transparent deletion sensitivities nevertheless
show what conclusions depend on the affected observations.

Dropping all 20 datasets that ever selected ExtraTrees leaves 77 datasets:

| Method | Macro width ratio, original | Macro width ratio, drop datasets | Mean dataset ratio, drop datasets | Score wins, drop datasets |
|---|---:|---:|---:|---:|
| PCS-UQ+ | 0.921 | 0.956 | 0.954 | 49/77 |
| CLEAR | 0.961 | 0.971 | 0.985 | 75/77 |
| CLEAR+ | 0.927 | 0.959 | 0.973 | 75/77 |

The broad CLEAR conclusion is robust: its mean dataset width ratio is virtually
unchanged and it wins score on 75/77 datasets. The stronger macro-width
reductions for PCS+ and CLEAR+ weaken because several ExtraTrees-affected
datasets have high paper-style width leverage.

The job-deletion sensitivity is also exported but is intrinsically unbalanced:
it removes 80 selected seed jobs, makes one dataset disappear, and leaves as few
as one seed on another. It is diagnostic only. Neither deletion analysis should
be described as the strict paper-model-pool result.

## Reproduce

```bash
python experiments/talent100-oob/analyses/mechanism/analyze_clear_mechanism.py \
  --rows experiments/talent100-oob/results/partial-2026-07-13/all_main_rows.csv \
  --out-dir experiments/talent100-oob/analyses/mechanism/outputs
python experiments/talent100-oob/analyses/mechanism/analyze_extratrees_sensitivity.py \
  --rows experiments/talent100-oob/results/partial-2026-07-13/all_main_rows.csv \
  --out-dir experiments/talent100-oob/analyses/mechanism/outputs
```

Source snapshot SHA-256: `33eb885b0dc2046baf456261a8e469de9a1893d25f6f27bae7cacf18f1310192`.
