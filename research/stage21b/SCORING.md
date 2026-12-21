# 21B scoring correction

The review of the sealed code during forecast generation, before inspecting any new results, found a mismatch with PLAN.md. The initial C prior omitted the four full-budget fixed filters despite computing their minimum. gradeb.py adds best_fixed to prior. This is the only change from evaluate.py. It also propagates to expanded prior. Forecasts, learning, test sets and thresholds are unchanged. The archived evaluate.py is retained solely for protocol.lock verification. Use gradeb.py for both cohorts. Compare with the archived version when auditing.
