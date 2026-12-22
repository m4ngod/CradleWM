"""Descriptive identity, reach and counterfactual comparison tables, after prediction lock."""
import csv,sys,json,hashlib
import numpy as np
from collections import Counter
from pathlib import Path
P=Path(sys.argv[1]);dest=P/'stats'
def write(name,data):
    with (dest/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def key(t):return tuple(int(t[k]) for k in ('f','j','r','mode'))
def tag(k):return '-'.join(map(str,k))
def diff(x,y):return float(x['R'])-float(y['R'])
def H(d):
    s=json.dumps(d,sort_keys=True,separators=(',',':'))
    return hashlib.sha256(s.encode()).hexdigest()
with (P/'results.csv').open(encoding='utf8') as f: rows=list(csv.DictReader(f))
data={(key(r),r['arm']):r for r in rows};keys=sorted(set(key(t) for t in rows))
arms=['active','random','full'];pairs=[];examples={}
for k in keys:
    if k[-1]!=1:continue
    with np.load(P/'pred'/('_'.join(map(str,k))+'.npz'),allow_pickle=False) as X:
        maps=json.loads(str(X['maps'])); notes=json.loads(str(X['notes']));initial=maps['initial_h']
        for a in arms:
            c=data[k,a+'_edit'];m=maps[a+'_edit_h'];t=np.array(m['theta'])
            made=bool(np.max(abs(t[:,1]))>1.e-9)
            changed=H(m)!=H(initial)
            adopted=c['rule']=='edit_h' and made
            if c['rule']=='edit_h':assert H(m)==c['sha']
            used=adopted and c['reuse']=='1'
            other=data[k,a+'_freeze']
            cv=notes[a]['cost']
            joint=used and c['strict']=='1'
            rec=dict(id=tag(k),design=k[0],policy=a,challenge=' '.join(map(str,X[a+'_id'])),
               diagnosis=int(c['diagnosis']),diagnosed=int(c['diagnosis']=='2'),selected=int(c['selected']),matching=int(c['selected']=='2'),
               matching_use=int(c['selected']=='2' and c['reuse']=='1'),strict=int(c['strict']),loop=int(c['loop']),
               edited_any=int(c['revised']),edited_used=int(c['revised']=='1' and c['reuse']=='1'),
               different=int(changed),created=int(made),dynamic_win=int(adopted),dynamic_use=int(used),dynamic_joint=int(joint),
               R=c['R'],S=c['S'],R0=c['R0'],S0=c['S0'],rule=c['rule'],cv=c['cv'],cv0=c['cv0'],
               objective_before=X[a+'_objective'][0],objective_after=X[a+'_objective'][-1],
               old_loss=cv['initial_h'],successor_loss=cv['edit_h'],largest_gate=np.max(abs(t[:,1])),
               initial=H(initial),successor=H(m),winner=c['sha'],local_use=c['reuse'],
               gain_over_freeze=diff(other,c),gain_over_random=diff(data[k,'random_edit'],c),gain_over_full=diff(data[k,'full_edit'],c))
            pairs.append(rec)
            if a!='active':continue
            # Descriptive example rule: first acquisition in grid order satisfying each condition.
            for label,cond in [('joint',joint),('hurt',used and c['harm']=='1'),('refused',adopted and not used),
                               ('edit_win',joint and diff(other,c)>1e-10)]:
                if cond and label not in examples:
                    examples[label]=dict(row=rec,initial=initial,successor=m,validation=notes[a],
                         commands=X[a+'_q'].tolist(),readings=X[a+'_v'].tolist(),cv=float(c['cv']),
                         sources={name:data[k,name] for name in ('active_edit','active_freeze','random_edit','full_edit')})
write('dynamic_trace.csv',pairs)
(dest/'examples.json').write_text(json.dumps(examples,indent=1,default=float),encoding='utf8')
out=[]
for a in arms:
    for f in [-1]+sorted(set(k[0] for k in keys)):
        z=[r for r in pairs if r['policy']==a and (f==-1 or r['design']==f)]
        out.append(dict(policy=a,design=f,n=len(z),**{q:sum(r[q]for r in z) for q in
            'diagnosed matching matching_use strict loop edited_any edited_used different created dynamic_win dynamic_use dynamic_joint'.split()}))
write('lineage.csv',out)
recs=[]
for mode in (1,2,0):
    for a in ['active_edit','random_edit','full_edit','active_freeze','old4','active_prior','active_create','active_before']:
        for f in [-1]+sorted(set(k[0] for k in keys)):
            sel=[data[k,a] for k in keys if k[3]==mode and (f==-1 or k[0]==f)]
            recs.append(dict(mode=mode,arm=a,design=f,n=len(sel),
              **{v:np.mean([float(r[v]) for r in sel]) for v in ['S','S0','R','R0','forced']},
              **{v:sum(int(r[v]) for r in sel) for v in ['reuse','write','loop','strict','harm','revised']}))
write('per_design.csv',recs)
for r in out:
    if r['design']==-1:print(r)
print('Examples',[(key,o['row']['id']) for key,o in examples.items()])

