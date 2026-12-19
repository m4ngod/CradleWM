# Replacement-site ablation

This supplement extends the first stage-ten curve experiment. The analysis plan and script were locally hashed before fitting the restricted variants. It is retrospective and uses previously studied scenarios. Read PLAN.md for the estimand and tests.

To run from this directory with the original stage-ten distribution extracted separately, invoke the following command. Replace the final argument with the directory containing the original stage-ten study.py and locked.json. Use Python with assertions enabled. The reference run used Python 3.13.7 and NumPy 2.4.6.

```powershell
python -B sites.py ../stage10
```

The script runs the original study's source-integrity check. It then regenerates 32 groups in four CPU workers, one BLAS thread per worker. It writes case metrics and temporary files to private/ in this directory, and replaces the two CSV tables here. The stage-ten study files are read-only inputs. The original raw records are unnecessary for this script. The aggregated means for the full and stage-nine arms must reproduce the original tables within absolute tolerance 1e-8. No learned function is transferred from sources to targets.

- site_means.csv reports mean absolute errors in mm on 256 standard and 48 shifted queries per object. Recovery counts objects whose standard-query RMSE is at most 20% of true response RMS. Accepted counts refer only to new site proposals, so the stage-nine row has zero by definition.
- site_pairs.csv reports each restriction minus the full curve model. Lower and upper endpoints are two-sided, Bonferroni-adjusted paired group bootstrap limits. Full wins count individual absolute-error reductions exceeding 1e-9 mm, with losses defined symmetrically.
- full uses all 219 distinct fingerprints. generic uses 63 local fingerprints. program uses 165 internal and terminal fingerprints derived from six earlier programs. Nine fingerprints belong to both restricted sets. A fingerprint groups sites with numerically matching normalized weighted moments of order 0 to 3 on independent probes. The number of fingerprints does not certify algebraic independence.

The site filter operates on the raw output of sites10.all_sites before applying the original canonicalization code to each subset. Both restricted arms retain the original alarm, acquisition path and stage-nine fallback. Prediction and review use the same indexed site list as fitting. Only the selected grow proposal in each arm is tested against the frozen incumbent.
