"""Exact re-selection on frozen candidate lists. No training or test-score routing."""
import sys, os
from pathlib import Path
D=Path(__file__).resolve().parent
ROOT=D.parent/'stage20'
sys.path.insert(0,str(ROOT))
from score20 import *
from learner20 import choose, competition
for key in ('TEMP','TMP'):os.environ[key]=str(D/'tmp')
GENERIC={'linear','full','generic_wire'}
OTHER={'self','drive_only'}
BASE={'stage19','legacy_single','cold','either'}

def extra(agent,slots):
    # No-pair legacy menu can differ from Stage 19 if the old controller composed.
    S=agent.single
    Z=agent.pairs
    assert all(v.name in BASE|GENERIC|OTHER for v in S)
    one=lambda names:[v for v in S if v.name in BASE|names]
    gr=[v for v in S if v.name in BASE or all(i in slots for i in v.src)]
    zz=[v for v in Z if set(v.src)<=slots]
    raw_bridge=[v for v in Z if v.name!='wire']
    return dict(legacy=competition(one(set())),generic=competition(one(GENERIC)),
                paironly=choose(one(set()),Z),paironly5=choose(one(set()),zz),
                fullonly=competition(one({'full'})),linearonly=competition(one({'linear'})),
                other=competition(one(OTHER)),slotsingle=competition(gr),slotfull=choose(gr,zz),
                withbridge=choose(S,raw_bridge),basis=competition(one({'linear','full'})),
                genwire=competition(one({'generic_wire'})),slotsgeneric=competition([v for v in gr if v.name in BASE|GENERIC]))

def replay(job):
    c,g=job
    st=c+str(g)
    folder=ROOT/'evidence'/'three'/st
    logs=[json.loads(t) for t in (folder/'log.jsonl').read_text('utf8').splitlines()]
    data=np.load(folder/'obs.npz',allow_pickle=False)
    model=CradleWM()
    kept=[]
    for k in range(9):
        slots={r['id'] for r in model.legacy.rows}
        r,u,y=[data[str(k)+z] for z in 'ruy']
        chosen=model.learn(r,u,y)
        log=logs[k]
        assert encode(chosen.meta())==encode(log['chosen'])
        assert encode([x.meta() for x in model.single+model.pairs])==encode(log['menu'])
        if k<4:continue
        ctrls=dict(cwm=chosen,**model.ctrl,**extra(model,slots))
        kept.append((k,slots,model.mode,ctrls))
    scored=[]
    stream=curriculum(c,g)
    for k,slots,mode,arms in kept:
        role,dev=stream[k]
        row=dict(panel=c,stream=st,visit=k,role=role,mix=int(role in ('ab','cd')),mode=mode,
                 slots=','.join(map(str,sorted(slots))),winner=arms['single'].name)
        for h in (8,32):
            x=probes(c,g,k,0,h)
            target=dev(x)
            cache={}
            for label,w in arms.items():
                if id(w.model) not in cache:
                    cache[id(w.model)]=mae(w.rollout(x)[:,-1],target)
                row[label+str(h)]=cache[id(w.model)]
        scored.append(row)
    return scored

def audit(dest):
    check()
    expected={(x['stream'],int(x['visit'])):x for x in read(ROOT/'results'/'main'/'scores.csv') if x['condition']=='three'}
    assert len(expected)==160
    with ProcessPoolExecutor(8) as ex:
        rows=[r for b in ex.map(replay,[(c,g) for c in 'efgh' for g in range(8)]) for r in b]
    assert len(rows)==len(expected)
    for r in rows:
        ref=expected[r['stream'],r['visit']]
        for k in r.keys() & ref.keys():
            if k.endswith(('8','32')):assert abs(r[k]-float(ref[k]))<1e-11,(r['stream'],r['visit'],k)
            else:assert str(r[k])==ref[k],k
    write(dest/'replay.csv',rows)
    mix=[r for r in rows if r['mix']]
    for x in rows[0]:
        if x.endswith('8'):print(x,round(mean(t[x] for t in mix),8))
    print('All 288 menus and decisions, all 160 targets and 2 horizons match.')
if __name__=='__main__':audit(D/'results')
