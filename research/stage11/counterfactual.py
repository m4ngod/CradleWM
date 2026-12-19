"""Post-fit falsification of the strict case. New random commands, no new labels for learners."""
from run import *
def main():
    from exam import make
    res=[]
    for group in range(16):
        data=json.loads((P/'private'/f'group{group:02d}.json').read_text('utf8'))
        lookup={(r['role'],r['family']):r for r in data['logs'] if r['policy']=='shared'}
        for j,(family,kind,src,dst) in enumerate(make(group)):
            r=lookup['target',family];p=lookup['source',family]
            if not r.get('install'):continue
            rng=np.random.default_rng([11734016,group,j,1])
            x=rng.uniform(-1.,1.,(464,8,3))
            tx=x[208:];z=x[:48];y=np.array(r['observations'])
            lib=invent.Rule.load(p['deployed_instruction'])
            clipped=invent.transfer(z,y,lib) # same bodies plus any head, no extra context
            outer=invent.Rule.load(r['install']);source=invent.Rule.load(p['graph'])
            clauses=[(invent.rebind(t,q),h) for t,h in zip(source.body,source.heads) if invent.signature(t)
                     for q in invent.permutations(range(3))]
            features=invent.heads(np.stack([invent.compute(t,z,{}) for t,h in clauses]))
            bare=invent.select(clauses,features[np.arange(len(clauses)),[h for t,h in clauses]],y,[])
            old=learner.incumbent.fit(z,y)
            fn=old.full if r['base_nonzero'] else zero
            if r['won']['cwm']:fn=invent.Rule.load(r['graph']).predict
            cmp=dict(cold=fn,candidate=outer.predict,heads_only=clipped.predict,bindings_only=bare.predict,
                     scratch=invent.Rule.load(r['graph']).predict,serial=invent.Rule.load(r['serial']).predict)
            values=dict(group=group,family=family,admitted=int(r['won']['install']))
            test=np.random.default_rng([114792,group,j]).uniform(-1.,1.,(4096,8,3))
            for mode,v in [('test',tx),('new',test)]:
                for k,f in cmp.items():
                    values[mode+'_'+k]=float(np.abs(f(v)-dst(v)).mean())
            values['new_op_gain']=values['new_heads_only']-values['new_candidate']
            values['betas']=json.dumps(outer.beta)
            values['bindings']=str(bare.export()['programs'])
            values['heads']=str(clipped.export()['programs'])
            res.append(values)
    if res:
        with (P/'results'/'caller_controls.csv').open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(res[0]));w.writeheader();w.writerows(res)
        for q in res:print(q['group'],q['family'],q['admitted'],*[round(v,4) for k,v in q.items() if k.startswith('new_')])
if __name__=='__main__':main()
