# Stage 11 offline scoring

Call `tables = scoring.analyze(rows, outdir)` from the stage11 directory. The function accepts an iterable of dictionaries, including `csv.DictReader` rows, and a directory path. It writes five UTF-8 CSV files and an audit JSON file. The returned dictionary has the filenames without extensions as keys. Supply a separate output directory for each run. Files with the same names are replaced. The scorer uses NumPy elementwise operations and reductions with no worker pools or matrix multiplication.

## Input design

Each row describes one evaluated arm on one object. The unique key is `(policy, role, family, group, arm)`. The function requires all 16 groups (0 through 15) and the same eight family labels per group. Each family belongs to a single kind. Six signal families cover familiar, recombine and joint. The remaining families are the null and hidden controls. Keep failed or rejected proposals in the table with their actual deployed predictions.

Both source and target are required for shared and active. Within each role and policy all cells must have identical arm coverage. Additional balanced arms appear in the descriptive tables only.

| Policy | Role | Required arms |
|---|---|---|
| active | both | old, cwm, scratch, kernel, houdini |
| shared | both | active list plus native, raw_h, raw_s, program |
| shared | target | shared list plus reuse, wrong, h_reuse, h_wrong, onlyreuse, onlywrong |

The minimum design contains 4,352 rows. Numeric fields must be finite. The scorer checks nonnegative `mae` (mm) and `seconds`, binary `hit`, `accept` and `new`, and `control` on the grid 0/8 to 8/8 or the missing sentinel -1. The caller computes normalized RMSE recovery, nonzero acceptance and use of an extension before aggregation. No raw predictions, model weights or simulator definitions enter the scoring function.

## Estimands

All planned comparisons use shared acquisition and the union of recombine and joint. The quantity is mean absolute error of the first arm minus mean absolute error of the second, in mm. For each group average evenly over the selected families. Subtract the paired averages and average over the 16 groups. Negative values favor the first arm. The policy comparison and all extra arms are descriptive.

| Table | Role | First arm | Comparators in order |
|---|---|---|---|
| primary | source | cwm | old, scratch, kernel, houdini |
| primary | target | reuse | cwm, wrong, h_reuse |
| primary | target | h_reuse | houdini |
| secondary | target | onlyreuse | onlywrong, scratch |

Use the same 20,000 draws of 16 whole groups with replacement for every contrast, preserving all within-group dependencies. Draw indices using `np.random.default_rng(110731).integers(0,16,size=(20000,16))`. Derive two-sided percentile intervals with linear interpolation at 0.025/m and 1 − 0.025/m. The two Bonferroni families have m = 8 and m = 2 respectively. Each targets 95% simultaneous coverage within its own family. A win requires a strictly negative upper endpoint before rounding. These are approximate bootstrap intervals across groups, conditional on the selected mechanisms, archive and implementation. They do not cover sampling of new mechanism families. With 16 groups the far tails warrant caution.

## Descriptive outputs

- `families.csv` reports each family. `kinds.csv` groups by kind. Both retain controls.
- `overall.csv` reports all signal families and the recombine+joint subset separately. Both exclude controls. All three tables stratify by policy, role and arm.
- `n` counts objects. Binary means are fractions. `control` averages the success fractions on objects that ran eight episodes. `n_control` counts those objects, and zero coverage yields an empty field. Unequal episode coverage can change the composition of this descriptive mean. `seconds` is the arithmetic mean of the caller's recorded times.
- `audit.json` records sample dimensions, labels, NumPy version and resampling settings.

Run `python -B -m scoring.test_scoring` for synthetic validation. The tests include unequal numbers of families per kind, an analytically checkable bootstrap contrast, unobserved controls, duplicate and incomplete rows, and input reordering.
