"""Matched noisy-trajectory baselines. Run with python -B baselines24.py for a smoke test.

Adapted from the internal Stage 16 implementations. For design, scope and
references see BASELINES.md. Only NumPy is required.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


def _inputs(u, y):
    u, y = (np.asarray(a, dtype=np.float64) for a in (u, y))
    if u.shape != (len(u), 8, 2) or y.shape != (len(u), 8, 5) or len(u) < 3:
        raise ValueError("Expected n >= 3, eight steps, two controls, five readings.")
    if not (np.isfinite(u).all() and np.isfinite(y).all()):
        raise ValueError("Training observations must be finite.")
    return u, y


def _folds(n):
    for j in range(3):
        held = np.arange(n) % 3 == j
        yield ~held, held


def _read(z, y, ridge=.16):
    z, y = z.reshape(-1, z.shape[-1]), y.reshape(-1, 5)
    a, b = z.mean(0), y.mean(0)
    x = z - a
    w = np.linalg.solve(x.T @ x + ridge*np.eye(x.shape[1]), x.T @ (y-b))
    return w, b - a @ w


def _decode(z, probe):
    return z @ probe[0] + probe[1]


def _sigmoid(x):
    return 1. / (1. + np.exp(-np.clip(x, -60., 60.)))


class _Adam:
    def __init__(self, p):
        self.m = [np.zeros_like(v) for v in p]
        self.v = [np.zeros_like(v) for v in p]
        self.t = 0

    def update(self, params, grads, lr, decay=0.):
        self.t += 1
        rate = lr * np.sqrt(1-.999**self.t) / (1-.9**self.t)
        for p, g, m, v in zip(params, grads, self.m, self.v):
            m *= .9
            m += .1*g
            v *= .999
            v += .001*(g*g)
            if decay:
                p *= 1-lr*decay
            p -= rate*m/(np.sqrt(v)+1.e-8)


# Action-conditioned vector JEPA. The loss predicts a stopped, moving
# observation encoding over withheld suffixes. Probe fitting is separate.
def _jinit(seed):
    rng = np.random.default_rng(seed)

    def layer(i, j):
        return rng.uniform(-1, 1, (i, j))/np.sqrt(i), np.zeros(j)

    lift = np.linalg.qr(rng.normal(size=(12, 5)))[0].T
    rec = np.linalg.qr(rng.normal(size=(32, 32)))[0]*.85
    p = [*layer(5, 24), *layer(24, 12), *layer(12, 32), *layer(2, 16),
         *layer(31, 32), rec, *layer(32, 12)]
    return lift, p


def _encode(x, lift, enc):
    w, b, v, c = enc
    a = x @ w + b
    s = _sigmoid(a)
    return x @ lift + .35*((a*s) @ v + c), a, s


def _rnn(p, u, init, visible):
    n, t, _ = u.shape
    a = u @ p[6] + p[7]
    s = _sigmoid(a)
    x = np.concatenate([u, a*s, visible], -1)
    v = (x @ p[8] + p[9]).transpose(1, 0, 2)
    h = np.empty((t+1, n, 32))
    h[0] = np.tanh(init @ p[4] + p[5])
    for i in range(t):
        h[i+1] = np.tanh(v[i] + h[i] @ p[10])
    z = h[1:].transpose(1, 0, 2) @ p[11] + p[12]
    return z, a, s, x, h


def _jgrad(p, lift, target, prefix, u, visibility, mask):
    n, t = prefix.shape[:2]
    code, pre, gate = _encode(prefix, lift, p[:4])
    seen = np.concatenate((code[None] * visibility, visibility), -1)
    vals = _rnn(p, u, np.tile(code[:, 0], (4, 1)), seen.reshape(4*n, t, 13))
    z, a, sig, x, h = vals
    pred = z.reshape(4, n, t, 12)
    error = (pred-target[None])*mask
    # The last two replicas also agree with the first open-loop forecast.
    agreement = (pred[2:]-pred[:1])*mask[2:]
    scale1, scale2 = 1/(n*12*25), .08/(n*12*9)
    dc = code-code.mean((0, 1))
    std = np.sqrt((dc*dc).mean((0, 1)) + .0001)
    objective = ((error*error).sum()*scale1 + (agreement*agreement).sum()*scale2
                 + .1*np.maximum(.35-std, 0.).mean())
    dz = (2*scale1)*error
    dz[2:] += (2*scale2)*agreement
    dz[0] -= (2*scale2)*agreement.sum(0)
    dz = dz.reshape(-1, 12)
    g = [None]*len(p)
    g[11] = h[1:].transpose(1, 0, 2).reshape(-1, 32).T @ dz
    g[12] = dz.sum(0)
    dh = (dz @ p[11].T).reshape(4*n, t, 32).transpose(1, 0, 2)
    dv = np.empty_like(dh)
    back = 0.
    for i in range(t-1, -1, -1):
        dv[i] = (dh[i]+back)*(1-h[i+1]*h[i+1])
        back = dv[i] @ p[10].T
    g[10] = h[:-1].reshape(-1, 32).T @ dv.reshape(-1, 32)
    dinit = (back*(1-h[0]*h[0])).reshape(4, n, 32).sum(0)
    g[4] = code[:, 0].T @ dinit
    g[5] = dinit.sum(0)
    dv = dv.transpose(1, 0, 2).reshape(-1, 32)
    g[8] = x.reshape(-1, 31).T @ dv
    g[9] = dv.sum(0)
    dx = (dv @ p[8].T).reshape(4*n, t, 31)
    da = dx[:, :, 2:18]*sig*(1+a*(1-sig))
    g[6] = u.reshape(-1, 2).T @ da.reshape(-1, 16)
    g[7] = da.sum((0, 1))
    de = (dx[:, :, 18:30].reshape(4, n, t, 12)*visibility).sum(0)
    de[:, 0] += dinit @ p[4].T
    de -= (.1/(n*t*12)) * dc * (std < .35) / std
    de *= .35
    g[2] = (pre*gate).reshape(-1, 24).T @ de.reshape(-1, 12)
    g[3] = de.sum((0, 1))
    db = (de @ p[2].T)*gate*(1+pre*(1-gate))
    g[0] = prefix.reshape(-1, 5).T @ db.reshape(-1, 24)
    g[1] = db.sum((0, 1))
    return objective, g


@dataclass
class _JEPA:
    p: list
    lift: np.ndarray
    reset: np.ndarray
    probe: tuple

    def latent(self, u):
        init = _encode(self.reset, self.lift, self.p[:4])[0]
        return _rnn(self.p, u, init, np.zeros((*u.shape[:2],13)))[0]

    def rollout(self, u):
        return _decode(self.latent(u), self.probe)


def _jtrain(u, y, seed, steps, validation=None):
    n = len(y)
    center = y.mean((0, 1))
    scale = max(np.sqrt(((y-center)**2).mean()), .1)
    z = (y-center)/scale
    reset = -center/scale
    prefix = np.concatenate((np.broadcast_to(reset, (n, 1, 5)), z[:, :-1]), 1)
    controls = np.tile(u, (4, 1, 1))
    cuts = np.array([0, 0, 2, 5])[:,None,None,None]
    times = np.arange(8)[None,None,:,None]
    visible = np.broadcast_to((times>0) & (times<=cuts), (4, n, 8, 1))
    mask = times >= cuts
    lift, p = _jinit(seed)
    ema = [x.copy() for x in p[:4]]
    optim = _Adam(p)
    scores = []
    for step in range(steps[-1]+1):
        if step in steps:
            model = _JEPA(p, lift, reset, ())
            model.probe = _read(model.latent(u), y)
            if validation is not None:
                a, b = validation
                scores.append(_loss(model.rollout(a), b))
        if step == steps[-1]:
            break
        target = _encode(z, lift, ema)[0]
        _, grad = _jgrad(p, lift, target, prefix, controls, visible, mask)
        norm = np.sqrt(sum(np.sum(g*g) for g in grad))
        if norm > 1:
            for g in grad:
                g /= norm
        optim.update(p, grad, .013 if step<108 else .004, .012)
        for v, w in zip(ema, p[:4]):
            v += .03*(w-v)
    return model, np.array(scores)


def _jfit(u, y, seed):
    steps = [0, 20, 48, 88, 124, 160]
    cv = sum(_jtrain(u[a], y[a], seed, steps, (u[b], y[b]))[1]
             for a,b in _folds(len(y)))/3
    idx = int(cv.argmin())
    return _jtrain(u,y,seed,[steps[idx]])[0], float(cv[idx]), 'jepa:step'+str(steps[idx])



# COMET. The slots are scalar measurements. Each recipient is paired with
# every context slot, including itself, and five independent mechanisms.
def _cinit(gen, hidden):
    mat = lambda i,j,s: gen.normal(size=(i,j))*s/np.sqrt(i)
    return [mat(25,5*hidden,1.2), np.zeros(5*hidden),
            mat(hidden,5,.4).T.copy(), mat(25,5,.12), np.zeros(5)]


def _controls(u):
    p = np.pad(u, ((0,0),(2,0),(0,0)))
    flag = np.zeros_like(u[:,:,:1])
    flag[:,0] = 1.
    return np.concatenate((u, p[:,1:-1], p[:,:-2], flag), -1)


def _pairs(y, controls):
    # Consolidate independent path and time axes for the slot-pair MLP.
    n = len(controls)
    slots = np.concatenate((y, np.broadcast_to(np.eye(5), (n,5,5))), -1)
    arr = np.empty((n,5,5,25))
    arr[:,:,:,:9] = slots[:,:,None,:]
    arr[:,:,:,9:18] = slots[:,None,:,:]
    arr[:,:,:,18:] = controls[:,None,None,:]
    return arr.reshape(-1,25)


def _logits(x, p):
    w,b,v,l,c = p
    a = x@w+b
    s = _sigmoid(a)
    h = (a*s).reshape(len(x),5,-1)
    y = np.einsum('nkh,kh->nk', h, v) + (x@l+c)
    return y, a, s, h


def _cgrad(x, p, task, mode):
    pred,a,s,h = _logits(x,p)
    pred = pred.reshape(-1,8,5,25)
    if mode == 'compose':
        logits = pred - np.max(pred, axis=-1, keepdims=True)
        prob = np.exp(logits)
        prob /= prob.sum(-1,keepdims=True)
        r = np.take_along_axis(prob, task, axis=-1)
        obj = -np.log(np.maximum(1.e-100,r)).mean()
        np.put_along_axis(prob, task, r-1., axis=-1)
        dy = prob / (len(pred)*8*5)
    else:
        err = pred-task
        if mode == 'warm':
            obj = (err*err).mean()
            dy = err*(2/err.size)
        else:
            win = np.argmin((err*err).mean(1, keepdims=True), axis=-1, keepdims=True)
            e = np.take_along_axis(err, win, axis=-1)
            obj = (e*e).mean()
            dy = np.zeros_like(err)
            np.put_along_axis(dy, win, e*(2/e.size), axis=-1)
    dy = dy.reshape(-1,5)
    dv = np.einsum('nk,nkh->kh',dy,h)
    da = (dy[:,:,None]*p[2]).reshape(len(x),-1) * s * (1+a*(1-s))
    return obj, [x.T@da, da.sum(0), dv, x.T@dy, dy.sum(0)]


def _ctrain(p, pairs, task, mode, epochs, lr):
    opt = _Adam(p)
    for j in range(epochs):
        _, grad = _cgrad(pairs,p,task,mode)
        opt.update(p, grad, lr if j < .75*epochs else .3*lr)


@dataclass
class _COMET:
    expert: list
    router: list
    center: np.ndarray
    scale: np.ndarray

    def rollout(self, u):
        n = len(u)
        origin = np.broadcast_to(-self.center/self.scale,(n,5))
        x = lag = lag2 = origin
        forecasts = np.empty((*u.shape[:2],5))
        for j,cmd in enumerate(_controls(u).transpose(1,0,2)):
            pairs = _pairs(np.stack((x,lag,lag2,origin),-1),cmd)
            scores = _logits(pairs,self.router)[0].reshape(n,5,25)
            winner = np.argmax(scores,axis=-1,keepdims=True)
            steps = _logits(pairs,self.expert)[0].reshape(n,5,25)
            increments = np.take_along_axis(steps,winner,axis=-1)[:,:,0]
            lag2, lag, x = lag, x, np.clip(x+increments,-4.,4.)
            forecasts[:,j] = x*self.scale + self.center
        return forecasts


def _cmodel(u, y, seed):
    gen = np.random.default_rng(seed)
    data = np.concatenate((np.zeros((1,5)),y.reshape(-1,5)))
    center, scale = data.mean(0), data.std(0).clip(.12)
    z = (y-center)/scale
    reset = -center/scale
    all_z = np.concatenate((np.broadcast_to(reset,(len(y),3,5)),z),1)
    visible = np.stack((all_z[:,2:-1],all_z[:,1:-2],all_z[:,:-3],
                        np.broadcast_to(reset,y.shape)),-1)
    pairs = _pairs(visible.reshape(-1,5,4),_controls(u).reshape(-1,7))
    task = (z-all_z[:,2:-1])[:,:,:,None]
    expert = _cinit(gen,20)
    _ctrain(expert,pairs,task,'warm',40,.025)
    _ctrain(expert,pairs,task,'compete',98,.014)
    e = _logits(pairs,expert)[0].reshape(-1,8,5,25)-task
    labels = np.argmin((e*e).mean(1,keepdims=True),axis=-1,keepdims=True)
    router = _cinit(gen,15)
    _ctrain(router,pairs,labels,'compose',64,.03)
    return _COMET(expert,router,center,scale)


def _cfit(u,y,seed):
    cv = sum(_loss(_cmodel(u[a],y[a],seed).rollout(u[b]),y[b])
             for a,b in _folds(len(y)))/3
    return _cmodel(u,y,seed), float(cv), 'comet:5x5'


# Classical 44-model FIR, ARX and kernel ARX bank from Stage 16.

def _menu():
    for lifting in ("linear", "square"):
        for ridge in (.035, .8, 4.):
            yield ("FIR", 8, lifting, ridge)
    for p in (1, 2, 3, 4):
        for lifting in ("linear", "square", "bilinear", "quadratic"):
            for ridge in (.05, 1.25):
                yield ("ARX", p, lifting, ridge)
    for p in (1, 2):
        for width in (.55, 1.4, 3.):
            yield ("KARX", p, "linear", width)


def _ridge(x, y, a):
    # Free intercept, standardized covariates with a scale floor.
    center = x.mean(0)
    scale = np.maximum(x.std(0), .18)
    xx = (x-center)/scale
    v = np.linalg.solve(xx.T@xx + a*np.eye(x.shape[1]), xx.T@(y-y.mean(0)))
    w = v/scale[:, None]
    return w, y.mean(0)-center@w


def _lift(u, basis):
    if basis == "linear":
        return u
    return np.concatenate((u, u*u, (u[..., 0]*u[..., 1])[..., None]), axis=-1)


def _design(x, u, start, basis):
    # x and u are [batch, lag, channel], ordered newest first.
    n = len(x)
    features = [x.reshape(n, -1), _lift(u, basis).reshape(n, -1), start]
    if basis in ("bilinear", "quadratic"):
        features.append((x[:, 0, :, None]*u[:, 0, None, :]).reshape(n, -1))
    if basis == "quadratic":
        i, j = np.triu_indices(x.shape[2])
        features.append(x[:, 0, i]*x[:, 0, j])
    return np.concatenate(features, axis=1)


def _lags(a, p):
    n, t, d = a.shape
    buf = np.concatenate((np.zeros((n, p-1, d)), a), axis=1)
    return np.stack([buf[:, p-1-j:p-1-j+t] for j in range(p)], axis=2)


def _kernel(z, rows, width):
    distance = (z*z).sum(1)[:, None]+(rows*rows).sum(1)[None, :]-2*(z@rows.T)
    return np.exp(-np.maximum(distance, 0)/(2*width*width))


@dataclass
class _Model:
    spec: tuple
    initial: np.ndarray
    low: np.ndarray
    high: np.ndarray
    center: np.ndarray
    axes: np.ndarray
    w: np.ndarray
    b: np.ndarray
    kernel: tuple | None = None

    def rollout(self, u):
        family, p, basis, scale = self.spec
        n, t, _ = u.shape
        if t == 0:
            return np.empty((n, 0, 5))
        if family == "FIR":
            design = _lags(_lift(u, basis), p).reshape(n, t, -1)
            # A fitted offset at each duration carries the free response.
            pred = design@self.w+self.b[np.minimum(np.arange(t), p-1)]
            return np.clip(pred, self.low, self.high)
        state = np.zeros((n, p, self.axes.shape[1]))
        state[:, 0] = (self.initial-self.center)@self.axes
        actions = _lags(u, p)
        boot = np.eye(p-1)
        start = np.zeros((n, p-1))
        output = np.empty((n, t, 5))
        for i in range(t):
            if i < p:
                start[:] = boot[i] if i < p-1 else 0.
            design = _design(state, actions[:, i], start, basis)
            if family == "KARX":
                mu, std, rows, alpha = self.kernel
                z = (design-mu)/std
                estimate = _kernel(z, rows, scale)@alpha + design@self.w+self.b
            else:
                estimate = design@self.w+self.b
            y = np.clip(estimate@self.axes.T+self.center, self.low, self.high)
            output[:, i] = y
            state[:, 1:] = state[:, :-1].copy()
            state[:, 0] = (y-self.center)@self.axes
        return output

    def terminal(self, u):
        u = np.asarray(u, dtype=np.float64)
        if u.shape[1] == 0:
            return np.broadcast_to(self.initial, (len(u), 5)).copy()
        return self.rollout(u)[:, -1]


class _Fit:
    def __init__(self, reset, u, y):
        self.initial = reset.mean(0)
        obs = np.concatenate((reset, y.reshape(-1, 5)))
        spread = np.maximum(np.ptp(obs, axis=0), .5)
        self.low = obs.min(0)-spread
        self.high = obs.max(0)+spread
        self.center = obs.mean(0)
        _, singular, vectors = np.linalg.svd(obs-self.center, full_matrices=False)
        rank = max(1, int((singular > 1.65*.06*np.sqrt(len(obs))).sum()))
        self.axes = vectors[:rank].T
        self.u = u
        self.y = y
        self.z = (y-self.center)@self.axes
        z0 = np.broadcast_to((self.initial-self.center)@self.axes, self.z[:, :1].shape)
        self.prev = np.concatenate((z0, self.z[:, :-1]), axis=1)

    def fit(self, spec):
        family, p, basis, reg = spec
        n, t = self.u.shape[:2]
        extra = None
        if family == "FIR":
            x = _lags(_lift(self.u, basis), p).reshape(n, t, -1)
            # Eliminate the time indicators before regularizing the lag coefficients.
            x0 = x.mean(0)
            y0 = self.y.mean(0)
            w, _ = _ridge((x-x0).reshape(n*t, -1), (self.y-y0).reshape(n*t, -1), reg)
            b = y0-x0@w
        else:
            lag_z = _lags(self.prev, p).reshape(n*t, p, -1)
            lag_u = _lags(self.u, p).reshape(n*t, p, -1)
            startup = np.tile(np.eye(t, p-1), (n, 1))
            x = _design(lag_z, lag_u, startup, basis)
            target = self.z.reshape(n*t, -1)
            if family == "ARX":
                w, b = _ridge(x, target, reg)
            else:
                w, b = _ridge(x, target, .25)
                mean = x.mean(0)
                std = np.maximum(x.std(0), .18)
                rows = (x-mean)/std
                alpha = np.linalg.solve(_kernel(rows, rows, reg)+.04*np.eye(n*t),
                                        target-(x@w+b))
                extra = (mean, std, rows, alpha)
        return _Model(spec, self.initial, self.low, self.high, self.center, self.axes,
                      w, b, extra)


def _loss(pred, y):
    err = np.abs(pred-y)
    return .65*err.mean()+.35*err[:, -1].mean()



def _ifit(u,y):
    reset = np.zeros((1,5))
    specs = list(_menu())
    cv = np.zeros(len(specs))
    for a,b in _folds(len(u)):
        bank = _Fit(reset,u[a],y[a])
        for j,spec in enumerate(specs):
            cv[j] += _loss(bank.fit(spec).rollout(u[b]),y[b])/3
    i = int(cv.argmin())
    return _Fit(reset,u,y).fit(specs[i]), float(cv[i]), 'sysid:'+str(specs[i])


@dataclass
class _Predictor:
    model: object
    cv: float
    choice: str

    def rollout(self, u):
        return self.model.rollout(np.asarray(u,dtype=np.float64))


def _features(y, quadratic):
    if not quadratic:
        return y
    i,j = np.triu_indices(y.shape[-1])
    return np.concatenate((y,y[:,:,i]*y[:,:,j]),axis=-1)


@dataclass
class _Adapted:
    source: _Predictor
    mode: str
    probe: tuple

    def rollout(self,u):
        z = (self.source.model.latent(u) if self.mode=='latent' else
             _features(self.source.rollout(u),self.mode=='quadratic'))
        return _decode(z,self.probe)


def _borrow(source,local,u,y):
    # The same calibrated sensor-transfer opportunities for each method.
    pred = source.rollout(u)
    best = local
    direct = float(_loss(pred,y))
    if direct < best.cv:
        best = _Predictor(source.model,direct,'reuse:direct')
    proposals = {'linear':pred,'quadratic':_features(pred,True)}
    if isinstance(source.model,_JEPA):
        proposals['latent'] = source.model.latent(u)
    for mode,z in proposals.items():
        for r in (.03,.16,1.5):
            loss = sum(_loss(_decode(z[b],_read(z[a],y[a],r)),y[b])
                       for a,b in _folds(len(u)))/3
            if loss < best.cv:
                best = _Predictor(_Adapted(source,mode,_read(z,y,r)),float(loss),
                                  'reuse:'+mode+':'+str(r))
    return best


def fit(u,y,seed):
    """Fit each learner independently, using only the supplied noisy paths."""
    u,y = _inputs(u,y)
    je_seed,co_seed = np.random.SeedSequence(int(seed)).spawn(2)
    return {'jepa': _Predictor(*_jfit(u,y,je_seed)),
            'comet': _Predictor(*_cfit(u,y,co_seed)),
            'sysid': _Predictor(*_ifit(u,y))}


def transfer(source_models,u,y,seed,cold=None):
    """Fit on new paths with optional access to a previous model of each kind.

    The optional cold argument must equal fit(u,y,seed) on these very paths.
    Providing that result avoids repeating identical training.
    """
    u,y = _inputs(u,y)
    if cold is None:
        cold = fit(u,y,seed)
    return {k:_borrow(source_models[k],cold[k],u,y) for k in ('jepa','comet','sysid')}

