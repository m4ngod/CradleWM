from lockb import *
def check(stage='final',seal=False):
    freeze()
    if stage=='second':
        paths=['SECOND.md','refit_agent.py','seal2.py','protocol.lock','code/coupled.py','diagnostic.lock']
        for k,v in json.loads((P/'diagnostic.lock').read_text('utf8')).items():assert sha(P/k)==v
    else:
        assert stage=='final'
        check('second')
        paths=['second.lock','second.py','worlds/panel_m.py','worlds/panel_n.py']
    digest={k:sha(P/k) for k in paths}
    f=P/(stage+'.lock')
    if seal:
        with f.open('x',encoding='utf8') as h:h.write(dump(digest))
    assert json.loads(f.read_text('utf8'))==digest
    return sha(f)
if __name__=='__main__':print(check(sys.argv[1],len(sys.argv)>2 and sys.argv[2]=='seal'))
