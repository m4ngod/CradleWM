# Learning a hidden balance and testing where it applies

[Short edition, pp. 6–7](../../paper/short/CradleWM-Short.pdf) · [Long edition, pp. 69–71](../../paper/long/CradleWM-Long.pdf) · [Study index](../studies.md)

The learner observes two commands and five noisy readings. A bounded state competes with a recurrent graph. A second experiment moves the two probes to the receiving instrument and fixes adoption at six proposals per twelve fits. Each policy uses at most 17 measured trajectories. Source screening and recipient probing are separate experimental arms.

| Experiment | Protocol | Aggregate results |
| --- | --- | --- |
| Initial cohort of 576 independent fits | [Primary plan](PLAN.md) | [Means](summary.json) · [40 contrasts](contrasts.csv) |
| New receiving paths for the same source models | [Directional test](DIRECTION.md) | [16 contrasts](direction.json) |
| Fresh cohort of 576 independent fits at the same settings | [Replication](REPLICATION.md) | [31 contrasts and means](replication.json) |
| Post hoc allocation within and across destination types | [Analysis](diagnose.py) | [Estimates](diagnosis.json) |

## Check the published results

Run from `research/stage25` in a clean checkout. These commands require no previous run or archived observations.

~~~sh
python -B verify_summary.py
python -B check.py --smoke
~~~

## Regenerate the simulations


Python 3.13.7 with NumPy 2.4.6 on Windows was used. Use a fresh checkout on a volume with at least 3 GB free. Only Python and NumPy are required. Use one BLAS thread and run without optimization (-O disables consistency checks). The worker count below can be reduced. Run in this directory. A full rerun replaces the local aggregate files.

~~~powershell
python -B check.py --smoke
python -B run.py 12
python -B check.py
python -B evaluate.py 8
python -B direction.py 12
python -B direction.py score
~~~

The first call regenerates one case in memory and checks the current protocol hash list. The second generates the private directory, which is omitted from the distribution. A completed forecast directory is protected against overwrite. check.py reconstructs six complete decisions and associated predictions, one in each family. evaluate.py verifies every archive against the locally generated forecast manifest before scoring. The last two calls repeat only the receiver-side direction check on fresh receiver data, saving predictions separately before scoring. The package contains only code, protocol documents, checksums and aggregate output. Numerical libraries and hardware can resolve tied graph searches differently. No network, weights or external input data are needed.

## Guide to outputs

- summary.json uses fixed family sets. a, b, c, d, e, f are dispenser, harvester, magnetic actuator, sorbent bed, pumped storage and friction guide. A multi-letter key means equal weight per family. Counts can be recovered from rates by multiplying by 96 fits per family, or 8 settings for repeat. r2 and within are averaged over proposed scalar states. Non-proposals contribute zero to success counts.
- S_main, R_main, D_main, X_main and *_s24 use the first paid pair. R_mean24, R_same_trigger, R_avg_legacy and R_avg_active average 16 alternative probe draws. The standard comparison maps a rejected offer to the receiver's local fit. Before = prior offer with veto, provided = challenger offer with veto, force = use the challenger with a fresh readout. Scratch and expanded use the larger local library. Loop, strict, plus and full are distinct events defined in PLAN.md. Fullplus intersects external validation with trace and stronger strict reuse.
- S_active, SF_active, T_active and X_active denote fixed-quota decisions (source offer with veto, source offer forced, receiver adoption, changed-family receiver adoption). Prefixes are followed by a policy name. The key without suffix gives MAE. The suffix _per_offer gives change per selected proposal. The suffix _harm_share gives fraction of selected proposals with increased error. The suffix _taken is the fraction of all cases that get both offered and adopted. The suffix _free uses the sign with no quota. The free suffix for none and all means retain the initial branch or always force the challenger. No receiver diagnostic uses the paid S probes.
- contrasts.csv contains the 40 planned comparisons with corrected bounds lower and upper, plus unadjusted lo95 and hi95. Positive delta favors the method. direction.json contains all 16 additional contrasts and aggregate rates. The direction test has separate new measurements and shares source fits.
- initial.lock archives the pre-correction digest list. Only protocol.lock is active for the main protocol. See DIRECTION.md for the reason and additional design. direction.lock also records the scoring and review code. The [study manifest](../studies.sha256) covers this directory. No private archive or per-case score is needed to read the aggregate results.
## Replication

After the above runs, or in a separate fresh copy with the shipped aggregate results, use the following commands.

~~~powershell
python -B replicate.py 12
python -B replicate.py score
python -B verify_summary.py
~~~

REPLICATION.md defines the follow-up after selecting a combination from the primary ablations. replication.json has a separate panel of 576 acquisitions and 31 corrected comparisons. In its means, old is the frozen Stage 24 source policy and policy is the bounded competition with the original history test. R0 / R1 are the two receiver endpoints. M0 / M1 describe a balanced mixture of unchanged and changed mechanisms. T and M are the corresponding receiver policies. U applies source selection to the same mixture with mandatory use. The _harm and _help values are fractions of all fits, so multiply them by two for shares among the six selected. The same factor applies to _gain for improvement per selected offer. The _free suffix indicates no quota. The full bundle provides 87 corrected aggregate contrasts across the initial study, direction supplement and fresh replication. verify_summary.py checks shipped or regenerated aggregate results in place with no private data.
## Descriptive decomposition

Run python -B diagnose.py after replicate.py score. This reproduces diagnosis.json. On the balanced mixture it compares recorded choices with the conditional expectation of a shuffled subset. Shuffle within the entire setting or separately within R and X, holding the realized number of adoptions fixed at each draw. No role information is supplied to an experimental policy. Values are the mean, 2.5th percentile and 97.5th percentile of paired setting resampling with seed 250495. This additional analysis was devised after reading the replication aggregates.
