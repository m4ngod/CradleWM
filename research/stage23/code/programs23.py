"""Transferable nonlinear histories selected by joint variable projection.

Each candidate supplies eight columns. The output recurrence is estimated by
the caller. All state transitions use only the two commands and past state.
"""
import numpy as np

_NAMES = (
    ("filter_then_clip", "clip_then_filter", "slack_then_lag", "transport_delay"),
    ("level_gain", "energy_gate", "adaptive_leak", "rectified_slew"),
    ("fill_and_bleed", "serial_store", "paired_stores", "overflow"),
)
_LABELS = ("chain", "modulate", "reservoir")


def _grid():
    # opcode, orientation, skew, left/right retention, width, response,
    # second pole and coupling. Endpoints are included for exact cancellations.
    grids = []
    for k in range(3):
        q = []
        for op in range(4):
            for angle in (np.arange(12) * np.pi / 6):
                for p, w, response, other in ((.34, .42, .66, .84),
                                             (.72, .80, .36, .63),
                                             (.9, 1.45, .84, .91),
                                             (.53, .33, .83, .42)):
                    q.append([op, angle, 0., p, p, w, response, other, .65])
        grids.append(np.asarray(q))
    return grids


_GRIDS = _grid()


def _simulate(k, params, u, clear=False):
    # Simultaneously simulate all proposals grouped by discrete operation.
    n, h = u.shape[:2]
    x0, x1 = u[:, :, 0:1], u[:, :, 1:2]
    out = np.empty((len(params), n, h, 8))
    for j in range(4):
        ids = np.flatnonzero(params[:, 0] == j)
        if not len(ids):
            continue
        _, angle, skew, p, q, w, rate, b, gain = params[ids].T
        left = x0*np.cos(angle) + x1*np.sin(angle)
        right = x1*np.cos(angle+skew) - x0*np.sin(angle+skew)
        a = d = c = f = 0.
        for t in range(h):
            x, y = left[:, t], right[:, t]
            if k == 0:
                if j == 0:
                    l, r = p*a+x, q*d+y
                    s, v = np.clip(l, -w, w), np.clip(r, -w, w)
                elif j == 1:
                    l, r = p*a+np.clip(x, -w, w), q*d+np.clip(y, -w, w)
                    s, v = l, r
                elif j == 2:
                    l = x+np.clip(a-x, -w, w)
                    r = y+np.clip(d-y, -w, w)
                    s, v = (1-rate)*c+rate*l, (1-rate)*f+rate*r
                else:
                    l, r = np.clip(p*a+x, -w, w), np.clip(q*d+y, -w, w)
                    s, v = a+0.*x, d+0.*y
                # Bound downstream traces by mixing filters at physical scale.
                if j != 2:
                    s = s*(1-b)+b*c
                    v = v*(1-b)+b*f
                cols = (s, v, s*v, s*s, v*v, l, r, l*r)
            elif k == 1:
                if j == 2:
                    # A third low-pass state changes the poles of both traces.
                    l = p*a*np.exp(-gain*c)+x
                    r = q*d*np.exp(-gain*c)+y
                else:
                    l, r = p*a+x, q*d+y
                if j == 1:
                    strength = np.sqrt(.5*(l*l+r*r))
                elif j == 3:
                    strength = np.maximum(l+gain*r, 0.)
                else:
                    strength = np.maximum(abs(l), abs(r)) + .35*np.minimum(abs(l), abs(r))
                s = c + np.where(strength > c, rate, 1-b)*(strength-c)
                v = 1/(1+gain*np.maximum(s-w, 0.))
                cols = (l, r, s, s*s, l*v, r*v, l*s, r*s)
            else:
                # Inventory, release, and an optional second compartment.
                inp = np.maximum(0., x+gain)
                gate = np.clip(.5+.45*y, 0., 1.)
                if j == 0:
                    fill = p*a+inp
                    s = np.minimum(fill, rate*gate)
                    l = np.minimum(w, fill-s)
                    r = q*d+s
                    v = fill-l-s
                elif j == 1:
                    fill = p*a+inp
                    s = np.minimum(fill, rate*(.25+gate))
                    l = np.minimum(w, fill-s)
                    r = np.minimum(1.+w, q*d+c+0.*x)
                    v = (1-q)*(d+0.*x)
                elif j == 2:
                    l = np.clip(p*a+x, -w, w)
                    r = np.clip(q*d+y, -w, w)
                    s = b*c+(1-b)*l*r
                    v = b*f+(1-b)*(l*l+r*r)
                else:
                    fill = p*a+inp
                    v = np.maximum(fill-w, 0.)
                    l = np.minimum(fill, w)*(1-rate*gate)
                    s = fill-v-l
                    r = q*d+s+gain*v
                cols = (l, r, s, v, l*r, l*gate, r*gate, s*v)
            if not clear:
                a, d, c, f = l, r, s, v
            out[ids, :, t] = np.stack(cols, axis=-1).swapaxes(0, 1)
    return out


def _quality(r, u, y):
    # Partial out the linear output dynamics. Ridge on state features keeps
    # redundant or nearly collinear histories from destabilizing the fit.
    centered = y-r.mean(0)
    past = np.zeros_like(centered)
    past[:, 1:] = centered[:, :-1]
    target = centered.reshape(-1, 5)
    base = np.column_stack([past.reshape(-1, 5), np.ones(len(target)), u.reshape(-1, 2)])
    inv = np.linalg.solve(base.T@base+np.diag([.34]*5+[.05]*3), base.T)
    error = target-base@(inv@target)
    ridge = np.eye(8)*(.055 if len(u) >= 8 else .10)
    def evaluate(k, q):
        z = _simulate(k, q, u).reshape(len(q), len(target), 8)
        tr = z.swapaxes(1, 2)
        g = tr@error
        m = tr@z - (tr@base)@(inv@z)
        w = np.linalg.solve(m+ridge, g)
        return np.sum(w*g, axis=(1, 2))
    return evaluate


def _record(k, p):
    j, a, skew, left, right, width, rate, other, gain = p.tolist()
    # Omit parameters unused by the selected recurrence.
    node = dict(group=_LABELS[k], op=_NAMES[k][int(j)], angle=a, skew=skew,
                width=width)
    if (k,j)!=(0,2):
        node["poles"]=[left, right]
    if (k!=0 or j==2) and (k,j)!=(2,2):
        node["rate"]=rate
    if (k==0 and j!=2) or k==1 or (k,j)==(2,2):
        node["secondary"]=other
    if k==1 or (k==2 and j!=2):
        node["gain"]=gain
    return [node]


def _decode(nodes):
    z, = nodes
    k = _LABELS.index(z["group"])
    return k, np.array([[_NAMES[k].index(z["op"]), z["angle"], z["skew"],
                         *z.get("poles",[0.,0.]), z["width"], z.get("rate",0.),
                         z.get("secondary",0.), z.get("gain",0.)]])


def features(nodes, u, clear=False):
    k, q = _decode(nodes)
    return _simulate(k, q, np.asarray(u, dtype=float), clear=clear)[0]


def topology(nodes):
    z, = nodes
    a = z["angle"]
    axes = [[i for i,v in enumerate((np.cos(t),np.sin(t))) if abs(v)>1e-9]
            for t in [a, a+z["skew"]+np.pi/2]]
    return [dict(group=z["group"], op=z["op"], axes=axes)]


def stateful(nodes):
    return True


def propose(r, u, y):
    score = _quality(np.asarray(r, float), np.asarray(u, float), np.asarray(y, float))
    rng = np.random.default_rng(230321)
    proposals = {}
    for k, key in enumerate(_LABELS):
        q = _GRIDS[k]
        values = score(k, q)
        for radius in (.22, .113, .063, .031, .015):
            ordered = np.argsort(-values, kind="stable")
            ii = ordered[:16]
            if radius >= .063:
                # Retain the leading representative of every operation even
                # when the winning mode dominates the first coarse grid.
                ii = np.unique(np.r_[ordered[:12],
                    [ordered[q[ordered, 0]==j][0] for j in range(4)]])
            elite = q[ii]
            trial = np.repeat(elite, 7, axis=0)
            eps = rng.normal(size=(len(trial), 8))*radius
            trial[:, 1] += eps[:, 0]
            vary = np.arange(len(trial))%7 >= 3
            trial[vary, 2] = np.clip(trial[vary, 2]+eps[vary, 1], -.8, .8)
            trial[:, 3:5] = np.clip(trial[:, 3:5]+eps[:, 2:4], -.4 if k!=2 else .06, .97)
            trial[:, 5] = np.clip(trial[:, 5]+1.6*eps[:, 4], .05, 3.)
            trial[:, 6:8] = np.clip(trial[:, 6:8]+eps[:, 5:7], .04, .98)
            trial[:, 8] = np.clip(trial[:, 8]+eps[:, 7], .04, 2.2)
            q = np.concatenate([elite, trial])
            values = np.concatenate([values[ii], score(k, trial)])
        proposals[key] = _record(k, q[values.argmax()])
    return proposals
