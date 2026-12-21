"""VCD-16: CPU, low-data vector adaptation of Lei, Schölkopf & Posner (2022)."""
import numpy as np
import torch


D, X, H = 5, 7, 10
# For one latent coordinate: 3 GRU input projections and a skip, 3 hidden
# projections, a Gaussian readout. Packed to share a single small batched matmul.
SIZES = ((X + 1) * (3 * H + 1), H * 3 * H, (H + 1) * 2)


def _mask(logits, rng=None):
    if rng is None:
        return (logits >= 0).float()
    u = torch.rand(logits.shape, generator=rng).clamp_(1e-6, 1-1e-6)
    p = torch.sigmoid(logits + torch.logit(u))
    return (p >= .5).float() + (p-p.detach())


def _encode(x, encoder):
    mu, logstd = (x @ encoder).chunk(2, dim=-1)
    return x+mu, (-3.0 + .6*logstd.tanh()).exp()


def _mechanisms(weights, graph):
    n = len(weights)
    wx, wh, out = weights.reshape(n*D, -1).split(SIZES, dim=1)
    wx = wx.reshape(n, D, X+1, 3*H+1)
    # Mask the inputs to each variable, including its linear skip. Bias is free.
    wx = torch.cat([wx[:, :, :X] * graph[None, :, :, None], wx[:, :, X:]], 2)
    return (wx.transpose(1, 2).reshape(n, X+1, D*(3*H+1)),
            wh.reshape(n*D, H, 3*H), out.reshape(n*D, H+1, 2))


def _gaussian(x, hidden, params):
    wx, wh, out = params
    n, b = x.shape[:2]
    inp = torch.bmm(x, wx[:, :-1])+wx[:, -1:]
    flat = inp.reshape(n,b,D,-1).transpose(1,2).reshape(n*D,b,-1)
    r, z, v, skip = flat.split([H,H,H,1],-1)
    rr, zz, vv = torch.bmm(hidden, wh).chunk(3,-1)
    h = torch.lerp((v+(r+rr).sigmoid()*vv).tanh(), hidden, (z+zz).sigmoid())
    g = torch.bmm(h, out[:, :-1]) + out[:, -1:]
    normal = g.view(n,D,b,2).transpose(1,2)
    return (normal[...,0]+skip.reshape(n,D,b).transpose(1,2),
            normal[...,1].clamp(-3.2,1.2), h)


def _predict(u, decoder, weights, graph):
    n = len(weights)
    b = u.shape[0]
    params = _mechanisms(weights, graph)
    h = u.new_zeros((n*D,b,H))
    z = u.new_zeros((n,b,D))
    steps = []
    for act in u.unbind(1):
        z, _, h = _gaussian(torch.cat([z,act.expand(n,-1,-1)],-1),h,params)
        z = z.clamp(-8,8)
        steps.append(z)
    return torch.stack(steps,2) @ decoder


def _objective(x, u, enc, dec, weights, graph, rng, rollout):
    n, b, t = x.shape[:3]
    mu, sd = _encode(x,enc)
    z = mu + sd * torch.randn(mu.shape, generator=rng)
    z = torch.cat((torch.zeros_like(z[:, :, :1]),z[:, :, :-1]), dim=2)
    par = _mechanisms(weights,graph)
    h = x.new_zeros(n*D,b,H)
    means, logs = [], []
    # The posterior is conditioned on the current measurement only. The
    # latent transition sees the previous posterior draw, or its own rollout.
    pred = z[:, :, 0]
    for obs,act in zip(z.unbind(2), u.unbind(2)):
        inp = pred if rollout else obs
        pred,ls,h = _gaussian(torch.cat((inp,act),-1),h,par)
        means.append(pred)
        logs.append(ls)
    p, logsd = torch.stack(means,2),torch.stack(logs,2)
    error = (p-mu).square()
    kl = logsd-sd.log()+.5*((sd.square()+error)*(-2*logsd).exp()-1)
    rec = (mu@dec-x).square()+sd.square()@dec.square()
    # The open-loop refinement includes supervised multi-step mean prediction.
    return (kl + 50.*rec + (7. if rollout else 2.)*(p@dec-x).square()).mean()


def _fit(params, rates, steps, objective):
    """Small independent Adam run, no global optimizer or generator state."""
    ps = [p.requires_grad_() for p in params]
    moments = [(torch.zeros_like(p),torch.zeros_like(p)) for p in ps]
    for i in range(steps):
        loss = objective(i, steps)
        grads = torch.autograd.grad(loss,ps)
        scale = (1-.999**(i+1))**.5 / (1-.9**(i+1))
        if i >= steps*4//5:
            scale *= .35
        with torch.no_grad():
            for p,g,(m,v),lr in zip(ps,grads,moments,rates):
                g = g.clamp(-5.,5.)
                m.lerp_(g,.1)
                v.mul_(.999).addcmul_(g,g,value=.001)
                p.addcdiv_(m,v.sqrt().add_(1e-8),value=-scale*lr)
    for p in ps:
        p.requires_grad_(False)
    return float(loss.detach())


class Agent:
    """All persistent state belongs to one chronological stream."""
    def __init__(self,seed:int):
        self.rng = torch.Generator(device='cpu').manual_seed(int(seed))
        self.enc = torch.zeros((D,D*2))
        self.dec = torch.eye(D)
        self.alpha = torch.full((D,X),1.6)
        self.alpha[:,:D].diagonal().fill_(3.5)
        self.alpha[:,D:] = 2.6
        self.shared = .12*torch.randn((D,sum(SIZES)),generator=self.rng)
        wx,wh,out = self.shared.split(SIZES,-1)
        wx = wx.view(D,X+1,-1)
        wx[:,:,-1].zero_()
        wx[:, :D, -1].diagonal().fill_(.65)
        wx[:, -1, :].zero_()
        out.view(D,H+1,2)[:,-1,:] = torch.tensor([0.,-.5])
        self.past = []

    @torch.enable_grad()
    def update(self,reset,u,y):
        # Origin and units use only the measurements of this encounter.
        self.origin = torch.tensor(np.asarray(reset),dtype=torch.float32).mean(0)
        a = torch.tensor(np.asarray(u),dtype=torch.float32)
        x = torch.tensor(np.asarray(y),dtype=torch.float32)-self.origin
        self.scale = x.square().mean((0,1)).sqrt().clamp_min(.15)
        x = x/self.scale
        if x.shape!=(12,8,D) or a.shape!=(12,8,2):
            raise ValueError("Expected 12 trajectories of 8 steps")
        first = not self.past
        enc,dec,alpha,shared = self.enc,self.dec,self.alpha,self.shared
        rng = self.rng
        if first:
            local, beta = shared.clone(), torch.full((D,),-8.)
        else:
            # Select a warm start by rolling stored transitions on paid paths.
            old = torch.stack([r[2] for r in self.past])
            err = (_predict(a,dec,old,_mask(alpha))-x).abs().mean((1,2,3))
            local = old[int(err.argmin())].clone()
            beta = torch.zeros(D)
        # Replay the nominal encounter together with the incoming one.
        xx = x[None] if first else torch.stack((self.past[0][0],x))
        aa = a[None] if first else torch.stack((self.past[0][1],a))

        def obj(i,steps,joint=True):
            g = _mask(alpha,rng)
            if first:
                W = shared[None]
            else:
                change = _mask(beta,rng)[:,None]
                mod = torch.lerp(shared,local,change)
                W = torch.stack((shared,mod)) if joint else mod[None]
            value = _objective(xx[-len(W):],aa[-len(W):],enc,dec,W,g,rng,
                               i>=steps*3//4)
            return value+.01*(alpha.sigmoid().sum()+beta.sigmoid().sum())

        if first:
            loss = _fit([enc,dec,shared,alpha],[.006,.006,.024,.063],128,obj)
        else:
            _fit([enc,dec,shared,alpha,local,beta],[.001,.001,.002,.016,.022,.11],24,obj)
            loss = _fit([local,beta],[.021,.104],84,
                        lambda i,n:obj(i,n,joint=False))
        self.graph = _mask(alpha)
        inter = _mask(beta)
        self.weights = torch.lerp(shared,local,inter[:,None])
        self.past.append((x,a,self.weights.clone()))
        return dict(steps=128 if first else 108,loss=loss,edges=int(self.graph.sum()),
                    changed=int(inter.sum()),mask=inter.int().tolist(),archive=len(self.past))

    @torch.no_grad()
    def predict(self,U):
        u = torch.tensor(np.asarray(U),dtype=torch.float32)
        path = _predict(u,self.dec,self.weights[None],self.graph)
        return (path[0,:,-1]*self.scale+self.origin).numpy().astype(float)
