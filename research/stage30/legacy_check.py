"""Optional historical crosscheck, requires the archived output CSV."""
import sys,csv
from pathlib import Path
def rows(p,arm):
 with open(p,encoding='utf8') as f:
    return {tuple(r[k] for k in ('f','j','r','mode')):r for r in csv.DictReader(f) if r['arm']==arm and r.get('pairs','4')=='4'}
a=rows(sys.argv[1],'old4');b=rows(sys.argv[2],'active')
assert a.keys()==b.keys() and len(a)==288
for k in ('selected','diagnosis','reuse','S','R','S0','R0','forced','loop'):
    delta=max(abs(float(a[i][k])-float(b[i][k])) for i in a)
    print(k,'max discrepancy',delta);assert delta<1e-10
print('PASS 288 paired historical decisions and endpoints')

