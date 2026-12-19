"""Only executable artifacts from all eligible cases, without raw training rows."""
from run import *
def export():
    items=[]
    for i in range(48):
        which='A' if i<16 else 'B'
        src=P/'private'/(f'group{i:02d}.json' if which=='A' else f'follow{i}.json')
        logs=json.loads(src.read_text('utf8'))['logs']
        d={(r['family'],r['role']):r for r in logs if r.get('policy','shared')=='shared'}
        for (name,key),r in d.items():
            if key!='source':continue
            t=d[name,'target']
            q=r['deployed_instruction'] if which=='A' else r['edit']
            if q is None:continue
            caller='install' if which=='A' else 'induced'
            items.append(dict(study=which,group=i,family=name,source=r['graph'],operation=q,
                      target=t[caller],deployed=t['won' if which=='A' else 'wins'][caller]))
    print('Executable transfer examples',len(items))
    (P/'results'/'rules.json').write_text(dump(items),encoding='utf8')
if __name__=='__main__':export()
