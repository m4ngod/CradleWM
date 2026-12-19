"""Post-score interpretation only. No object, rule, or deployment choice is updated."""
from next_check import *
from order.model import load
from final_exam import make
from language12 import RuleBook
def diagnose():
    root=P/'results'/'F'
    lib=json.loads((root/'operators.json').read_text('utf8'))
    # Supply a fictional linear calibration panel (1 unit input = 1 mm).
    dials=np.zeros((16,8,3));dials[:8,:,0]=np.eye(8)*.2;dials[8:]=-dials[:8]
    def slope(y):return (y[:8]-y[8:])/.4
    def src(z):return z[:,-1,0]
    def signs(y):return ''.join('+' if t>1e-6 else '-' if t< -1e-6 else '0' for t in y)
    out=[]
    for g,q in enumerate(lib):
        yoke,diff=make(g+64,[(src,None,None,None)])[0][1:3]
        rule=load(q['rules'][1]['full'])
        response=slope(rule.run(lambda a,b:a,dials))
        truth=slope(diff(dials))
        # Equal final command after an opposite, large, penultimate excursion.
        # The source is now scaled to 4 mm, to cross the backlash threshold.
        z=np.zeros((2,8,3));z[:,-2,0]=[1,-1]
        yoke=make(g+64,[(lambda z:4*src(z),None,None,None)])[0][1]
        pred=load(q['rules'][0]['full']).run(lambda a,b:4*a,z)
        out.append(dict(group=g,reference=signs(truth),learned=signs(response),match=int(signs(truth)==signs(response)),
            coeff=encode(response),true_slack=float(np.ptp(yoke(z))),estimated_slack=float(np.ptp(pred))))
    print('Differential sign pattern:',sum(t['match'] for t in out),'/16')
    print('Slot range (true / estimated):',*[np.mean([q[k] for q in out]) for k in ('true_slack','estimated_slack')])
    print(out[0])
    if (root/'mechanism.csv').exists():compare(out,readroot(root,'mechanism'))
    else:write(root,'mechanism',out)
def check_files():
    import recall
    for m in 'CDEF':
        root=P/'results'/m
        a=readroot(root,'recall')
        means,tests=recall.summarize(a)
        compare(means,readroot(root,'recall_means'));compare(tests,readroot(root,'recall_tests'))
        assert all(int(r['paid'])==(0 if r['arm']=='oracle' else 8)==len(set(r['queries'].split())) for r in a)
    assert digest([P/'last/runner.py'])==json.loads((P/'last/runner.json').read_text())
    assert digest([P/'last/sealed.json'])==json.loads((P/'last/exam.json').read_text())['prior']
    try:RuleBook().admit(None,[('a',True),('a',True),('b',False)])
    except ValueError:pass
    else:raise AssertionError('Allowed duplicate votes')
if __name__=='__main__':
    check_files();diagnose()

