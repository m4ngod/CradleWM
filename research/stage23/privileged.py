"""Evaluator-only privileged latent ablations. No access by induction, selection, or real predictions."""
from extension import *
from worlds import panel_e, panel_f

def trace_e(g,u):
    docks,fill,bias,rate,loss,patience=panel_e._SETTINGS[g]
    n=len(u)
    bikes=np.full(n,docks*fill)
    a,b,ma,mb=np.zeros((4,n));prev=np.full(n,fill<=.5)
    bits=[];flux=[]
    for x,y in u.transpose(1,2,0):
        a=.84*a+np.minimum(np.maximum(0,docks+6-bikes-a),(.12+.87*(1+x)**2)*(1+bias))
        b=patience*b+(.12+.87*(1+y)**2)*(1-bias)
        d=a-b+.55*(docks*.5-bikes)
        cur=np.where(abs(d)<.67,prev,d>0)
        cap=rate*(1-loss*(cur!=prev))
        ret0=np.where(cur,np.minimum(np.minimum(a,docks-bikes),cap),0.)
        rent0=np.where(cur,0.,np.minimum(np.minimum(b,bikes),cap))
        ret=np.where(cur,ret0,np.minimum(np.minimum(a,docks-bikes+rent0),cap-rent0))
        rent=np.where(cur,np.minimum(np.minimum(b,bikes+ret0),cap-ret0),rent0)
        bits.append(np.stack([prev,cur],1));flux.append(np.stack([ret,rent],1))
        bikes=np.clip(bikes+ret-rent,0,docks)
        a-=ret;b-=rent
        ma=.38*ma+.62*ret;mb=.38*mb+.62*rent;prev=cur
    z=np.column_stack([bikes/docks,a,b,ma,mb])
    out=np.tanh((z-[.5,.8,.8,1.35,1.35])/[.28,1.5,1.5,.75,.75])*[1.9,2,2,1.9,1.9]
    np.testing.assert_allclose(out,panel_e.make(g)[1](u),rtol=1.e-10,atol=1.e-10)
    return np.stack(bits,1).astype(float),np.stack(flux,1)
def trace_f(g,u):
    capacity,inlet,exhaust,trip,retain,spring=panel_f._SETTINGS[g]
    n=len(u)
    stock=np.full(n,capacity);p=np.full(n,.48);prev=np.zeros(n,dtype=bool)
    v,j,b=np.zeros((3,n));bits=[];flux=[]
    for fill,trig in (.5+.5*u).transpose(1,2,0):
        q=np.minimum(np.minimum(inlet*fill,np.minimum(stock,1-p)),.52*np.maximum(1.35*stock/capacity-p,0))
        stock-=q;p+=q
        cur=(prev&(trig>trip-.36)&(p>.15))|((trig>trip)&(p>.46))
        v+=np.clip(cur.astype(float)-v,-.62,.48)
        w=np.minimum(p,exhaust*v*np.sqrt(p))
        bits.append(np.stack([prev,cur],1));flux.append(np.stack([q,w],1))
        p=.985*(p-w)
        j=retain*j+w-spring*b;b=b+j
        prev=cur
    z=np.column_stack([stock/capacity,p,v,j,b])
    scale=[.12*np.sqrt(2.5/capacity),.26,.43,.26*(exhaust/.46)*(retain/.70),.52*(exhaust/.46)*(.21/spring)**.7]
    out=(z-[.5,.46,.44,-.06,.86])/scale
    np.testing.assert_allclose(out,panel_f.make(g)[1](u),rtol=1.e-10,atol=1.e-10)
    return np.stack(bits,1).astype(float),np.stack(flux,1)
def audit(root):
    verify()
    ref=json.loads((OUT/'forecasts.lock').read_text('utf8'))
    rows=[];old={(r['stream'],int(r['rep'])):r for r in read(OUT/'scores.csv') if r['role']=='C'}
    for c,trace in [('e',trace_e),('f',trace_f)]:
        for g in range(8):
            f=sequence(c,g)[1][1]
            for s in range(6,9):
                sid=c+str(g);item=sid+'_'+str(s)+'/log.json'
                assert sha(root/item)==ref[item]
                h=source(root,c,g,s)[1]
                r,u,y=paid(f,c,g,s,1)
                assert h['paid']==key([r,u,y])
                bit,fl=trace(g,u)
                k=h['local']
                for horizon in [8,32]:
                    x=test(c,g,s,1,horizon);truth=f(x)
                    b,t=trace(g,x)
                    row=dict(stream=sid,rep=s,panel=c,horizon=horizon,threshold=line(truth))
                    # Cyclically reassign complete binary histories within train and test separately, no fixed points.
                    def oracle(b,t,mode):
                        if mode=='base':return b[...,:0]
                        if mode=='sham':return np.roll(b[...,1:],1,axis=0)
                        if mode=='lag':return b[...,:1]
                        if mode=='event':return b[...,1:]
                        if mode=='flows':return t
                        raise ValueError
                    for mode in ['base','sham','lag','event','flows']:
                        class Priv(Flow):
                            def features(self,x0):
                                yes=x0 is u
                                p=oracle(bit,fl,mode) if yes else oracle(b,t,mode)
                                return np.concatenate([super().features(x0),p],-1)
                        fitted=Priv(k,r,u,y)
                        row[mode]=mae(fitted.rollout(x)[:,-1],truth)
                    if horizon==8:
                        assert abs(row['base']-float(old[sid,s]['local8']))<1.e-10
                    rows.append(row)
    save(OUT/'privileged_rows.csv',rows)
    tab=[]
    for c in 'ef':
        for h in [8,32]:
            q=[v for v in rows if v['panel']==c and v['horizon']==h]
            row=dict(panel=c,horizon=h,n=len(q))
            for m in ['base','sham','lag','event','flows']:
                row[m]=mean(v[m] for v in q)
                row[m+'_count']=sum(v[m]<=v['threshold'] for v in q)
                row[m+'_wins']=sum(win(v[m],v['base']) for v in q)
            tab.append(row)
    save(OUT/'privileged.csv',tab)
if __name__=='__main__':audit(P/'newruns')
