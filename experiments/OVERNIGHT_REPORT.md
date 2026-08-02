# PCS-UQ overnight report — 2026-07-14

## Executive findings

1. **The plotted fixed-XGBoost split arm was the wrong paper split.** The former artifact used the appendix 75/25 inner allocation (60/20/20 overall), not the paper-primary even 50/50 inner allocation (40/40/20). A corrected 17-dataset × 10-seed run completed 170/170 jobs and reproduces archived paper-run widths to max absolute error 5.21e-9. The corrected Additive split ratios are 1.4022913514 (ratio of macro means) and 1.4338658328 (mean dataset ratio), replacing 1.310/1.312. The old arm is preserved and explicitly labeled 75/25 sensitivity.

2. **Kin8nm is a provenance/code-history discrepancy, not one simple bug.** Same-seed B=1000 widths: current repository capped 64-unit MLP 0.27905; uncapped original-class 0.26473; aligned implementation 0.22694; paper-default 100-unit MLP capped 0.24774; paper table 0.256. The cap explains 27.49% of capped-to-aligned difference. Git history shows the MLP changed from 100 to 64 units shortly before checked artifacts; the hidden-layer change alone shifts seed 777 by -0.03132. Exact paper environment/artifact is absent, so the exact 0.256 cannot be uniquely recovered.

3. **CLEAR gains are associated with heterogeneity, not just global shrinking.** PCS width heterogeneity and CLEAR score gain have a weak exploratory Spearman correlation of 0.161 (CLEAR+: 0.186), neither confirmatory. In the lowest heterogeneity quartile CLEAR score improves 4.82% while width narrows 4.81%; in the highest quartile score improves 8.16% even though mean width is 2.71% wider. The decomposition supports redistribution, not indiscriminate shrinking; it is association, not causal proof.

4. **CLEAR+ is a sparse rescue, not a broad improvement.** On 922 paired jobs it ties CLEAR exactly 636 times; beta is positive in 286 jobs across 44/97 datasets. Only 32/97 datasets improve average score. `chscase_foot` supplies 65.2% of positive macro-width gain, and the top five supply 84.7%. The `chscase_foot` effect persists across all available seeds and is not corruption.

5. **ExtraTrees and Computer feature scope do not drive the main conclusions.** ExtraTrees appears in 80/942 jobs across 20 datasets. Deleting every affected dataset leaves CLEAR with mean dataset width ratio 0.985, macro ratio 0.971, and score wins on 75/77 datasets. Excluding Computer changes the fixed-XGB alternate split macro ratio from 1.310 to 1.336, so its historical five-feature mismatch masks rather than creates that inefficiency; other headline ratios barely move.

## Corrected canonical width ratios

| Suite | Method | Ratio of macro means | Mean dataset ratio |
|---|---|---:|---:|
| Aligned 17 | Additive split (primary 50/50, fixed XGB) | 1.402291 | 1.433866 |
| Aligned 17 | Additive OOB | 1.076887 | 1.045916 |
| Aligned 17 | PCS-UQ | 1.000000 | 1.000000 |
| Aligned 17 | PCS-UQ+ | 0.965247 | 0.953857 |
| Aligned 17 | CLEAR | 1.006358 | 0.989634 |
| Aligned 17 | CLEAR+ | 0.999848 | 0.983771 |
| TALENT 97 | Additive split | 1.100754 | 1.247596 |
| TALENT 97 | Additive OOB | 1.059833 | 1.172143 |
| TALENT 97 | PCS-UQ | 1.000000 | 1.000000 |
| TALENT 97 | PCS-UQ+ | 0.920568 | 0.945703 |
| TALENT 97 | CLEAR | 0.960852 | 0.984921 |
| TALENT 97 | CLEAR+ | 0.926774 | 0.967541 |

TALENT values remain partial/frozen: 942/1000 main jobs and 84/100 sensitivity jobs, with 99 represented datasets and 97 plotted after the exact exclusions `mv` and `Brazilian_houses_reproduced`.

## Repository and code cleanup

- Round 1: five experiment areas, 418 verified repository moves/copies, 521 completed aligned artifacts / 425,009,651 bytes externalized with hashes; active TALENT/SCF untouched; venv moved outside repo with compatibility symlink; 20 focused tests passed.
- Round 2: corrected primary split integrated; alternate preserved; plotter reduced 1,096 → 303 lines (plus tiny post-review visual patch); tests reduced 402 → 165 lines; corrected runner 143 lines; 25 focused tests passed.
- Independent visual review found the original censor arrows insufficiently explained; canonical figures were regenerated with explicit `↑ dataset ratio above 1.5`, lower unclipped labels, and lighter points. Plot tests remained 5/5.
- Round 3: classified all 691 remaining completed-note artifacts (128,053,860 bytes); moved 111 compact files into experiment archives, externalized 578 artifacts / 127,134,908 bytes with a new hash ledger, and deleted only one exact duplicate plus one operational log. `notes/pcsuq-plus` and `notes/clear-plus` are gone. `notes/` now contains only the 74 MB frozen TALENT tree and two compatibility symlinks. `/root/pcsuq-artifacts` is 531 MB. Independent rehash found 578/578 destinations present, zero recorded or live hash mismatches, and the exact 25-test suite passed again.
- Full-repository collection exposed one SCF smoke-script import that depended on manually supplied `PYTHONPATH`; the script now derives its repo and experiment paths. Final validation: **233 tests and 4,059 subtests passed** in 6m15s, with one nonfatal synthetic Lasso convergence warning; the intended smoke executable also returned `SETUP_OK imports=8 protocol=aligned_two_stage_oob_v1 uncapped=true`.

## Additional artifact-only audits

- **CLEAR paper aggregation:** Official code first averages each method across seeds within dataset, computes `baseline_mean / CLEAR_mean` (equivalently `(baseline_mean - CLEAR_mean) / CLEAR_mean` for the stated percent increase), then averages across datasets. Thus the manuscript’s “PCS is 17.5% wider” is the mean-dataset-ratio estimand; expressed as a CLEAR reduction on the PCS denominator it is about 14.9%. This ordering matches the second pane of our ratio figures, not the macro ratio-of-means pane.
- **Naval:** No new fit is needed. Existing capped fixed-XGBoost diagnostics are already pathological at every bootstrap count; at B=1000 the available seed has coverage 0.9950, scaled width 0.00230, and gamma 1.000. Capped fixed-RandomForest at B=300 is nominal (coverage 0.9053, scaled width 0.00190, gamma 1.923), while uncapped aligned selection chooses ExtraTrees/RandomForest and is nominal overall (0.8999). Thus center-model selection is the primary driver; capping is secondary because it changes which center wins, and B is tertiary. Environment/implementation is ruled out for these exact diagnostics by zero original-versus-local interval differences. The earlier hypothesis that ExtraTrees itself caused the overcoverage was backwards.
- **Pointwise ratios:** Diagnostic only. The retained pathology table shows tiny PCS widths can drive pointwise ratio means into the hundreds and maxima above 1,900; medians can also explode for constant-width additive methods. Primary dataset ratios of mean widths avoid this denominator pathology.
- **Beta activity:** Positive beta is not preferentially selected on high-heterogeneity jobs. At dataset level activation rate correlates negatively with PCS width CV (`rho=-0.186`, unadjusted `p=0.068`) and test size (`rho=-0.264`, `p=0.009`). Mean activation is 0.469 in the smallest-$n$ quartile versus 0.257 in the largest; it is 0.145 in the highest-CV quartile, where no dataset activates beta on every available seed. Across the full 99-dataset snapshot, however, 13 complete datasets activate beta on all 10 seeds (17 datasets on every available seed), so the rescue is persistent within a subset rather than random seed noise. Active jobs use lower gamma on average (0.553 versus 0.781). Beta magnitude itself correlates strongly with response range (`r=0.785`) and therefore should not be interpreted as rescue strength. Aleatoric-learner activation rates are fairly similar (QRF 0.277, GAM 0.322, QXGB 0.381), while center-learner rates vary more but are confounded by dataset and small cell counts. This supports a sparse small-data/component-rescue interpretation, not a general high-heterogeneity mechanism; all associations are exploratory on the partial snapshot.


## Remaining work / deliberate non-actions

- Do not query, retry, or resubmit unfinished SCF jobs until Anthony asks; active TALENT paths and bundle remain frozen.
- Full TALENT completion remains the only blocking production computation.
- The aligned OOB aggregate intentionally retains the documented historical five-feature Computer result; TALENT uses all features.
- No commits or pushes were made.
