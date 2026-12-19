# Stage 11 reference methods

The adapter batches the existing stage 11-B fitting calls so the arms that reuse a proposal receive exactly the same proposal. The controller and HOUDINI code are unchanged in ../prior. No simulator, family ID, hidden parameters, scoring observations or source measurement records are requested by these methods.

```python
import baselines
submit = baselines.fit(x, y, review_x)    # 48 labels, 16 unlabelled histories
src = submit(review_y)                    # 16 labels, exactly once
next_submit = baselines.fit(x2, y2, review_x2, source=src['source'])
dst = next_submit(review_y2)
pred = dst['rule11'](score_x)
```

The fit and review histories are disjoint and distinct, with shape (n, 8, 3) and entries in [-1, 1]. Responses have shape (n,). The only allowed source transfer is the trusted JSON-serializable src['source'] of one designated predecessor. It may be saved, restored and reused unchanged. 'log' contains timing in wall-clock seconds, the graph or serial route, proposal acceptance, and source availability and selection flags. Times describe shared work. The timing fields for individual components occur only when the corresponding call actually ran. Do not sum the component times with before_review.

| Key | Behavior |
|---|---|
| raw_old / old | Training-selected stage 10 forecaster, directly and after competing against zero. The latter is the shared fallback. |
| cwm11 | Stage 11-B auto. Prefix error on the last 12 of 48 selects the graph or serial proposal, with ties favoring serial. |
| open | Stage 11-B graph with nomination gates removed. Its source decision governs edit export, independent of the auto decision. |
| rule11 | Induced context from the source, applied to new subexpressions of the target draft. If absent, submit open. |
| h / raw_h | HOUDINI enumerative adaptation, reviewed and unreviewed. |
| h_transfer | HOUDINI trained with a frozen source module available as an option. If absent, submit the ordinary cold model. |
| rule_all / h_all | Like rule11 / h_transfer with a less restrictive source deposit policy. |
| raw_h_transfer | Source cold module always supplied for target search when available. Direct, unreviewed target output. |

Each reviewed challenger gets a single duel against old on the same 16 observations. The fallback and its competitors all commit their vectors before receiving those readings. A challenger passing review can still be worse on held-out histories. In the strict source policy, only an open or cold HOUDINI proposal that displaced old can supply an edit or network respectively. A graph also needs a positive bypass score to supply an edit. In the broad source policy (source['all']), the source competitor needs to win against zero. In both policies the transfer arm on the receiving side uses the same old fallback and keeps the original one-shot duel. In both cases source availability, internal HOUDINI reuse and final acceptance are distinct events.

Run `python -B -m baselines.test_baselines` in the stage 12 directory. The four development-only fixtures exercise JSON round-trips, strict and broad transfer, zero fallback, single consumption of the review and both auto routes. The test injects an eligible broad source into the strict slot in the final fixture solely to ensure that nonempty strict transfer is tested. Test inputs are unrelated to any formal sample. Use Python 3.13 and NumPy 2.4 with one thread per BLAS worker as in stage 11.
