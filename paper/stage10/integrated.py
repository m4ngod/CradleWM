"""One controller for unknown operation, spatial argument and temporal argument."""
from runtime import *
import model,rewire
from temporal import projection

def propose(X,y):
    spatial,grid=rewire.search(X,y)
    timefit=projection.learn(X,y)['update']
    z=(X[:,:,timefit.axis]@timefit.time*np.sqrt(3.))[None]
    risk=float(projection.fit(z,y,timefit.width)[0][0])
    arms={'spatial':spatial,'temporal':timefit}
    return arms,grid,dict(spatial=spatial.risk,temporal=risk)
def learn(pool,measure,rx,review,audit=False):
    ids=[];obs=[];box={}
    def ask(i):
        ids.append(i);obs.append(measure(i))
        return obs[-1]
    def before():
        assert len(ids)==48 and not box
        pars,grid,risk=propose(pool[ids],np.array(obs))
        route=min(risk,key=risk.get)
        forecasts={'full':pars[route]}
        if audit:forecasts.update(no_space=pars['temporal'],no_time=pars['spatial'],grid=grid)
        box.update(forecasts=forecasts,route=route,spatial=pars['spatial'],time=pars['temporal'],
                   pending={k:f(rx) for k,f in forecasts.items()})
        box['held']=review();return box['held']
    pred,state=model.learn(pool,ask,rx,before)
    current=pred['grow'];b=current(rx)
    report={}
    for k,f in box['forecasts'].items():
        use=bool(state['trigger'] and duel(box['pending'][k],b,box['held']))
        pred[k]=f if use else current;report[k]=use
    spatial=box['spatial'];clock=box['time']
    state.update(route=box['route'],adopt=report,axis=spatial.q.tolist(),
                 spatial_site=spatial.site,temporal_weights=clock.time.tolist(),temporal_axis=clock.axis)
    return (pred if audit else pred['full']),state
