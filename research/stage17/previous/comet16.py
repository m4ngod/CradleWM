"""COMET-style control for five anonymous scalar probes. See comet16.md."""
import math
import numpy as np
import torch
from torch.nn import functional as F


K, M, D = 5, 5, 25
N_TRAIN = 9


def _tensor(a):
    return torch.tensor(np.asarray(a), device="cpu", dtype=torch.float32)


def _net(gen, hidden):
    def mat(i, j, scale=1.0):
        return scale*torch.randn(M, i, j, generator=gen)/math.sqrt(i)
    return (mat(D, hidden, 1.2), torch.zeros(M, 1, hidden),
            mat(hidden, 1, .4), mat(D, 1, .12), torch.zeros(M, 1, 1))


def _evaluate(params, pairs):
    # No shared weights between mechanisms. Vectorize the five independent MLPs.
    w, b, v, linear, c = params
    x = pairs.reshape(-1, D).unsqueeze(0).expand(M, -1, -1)
    h = F.silu(torch.bmm(x, w)+b)
    y = torch.bmm(h, v)+torch.bmm(x, linear)+c
    return y.reshape(M, *pairs.shape[:-1]).movedim(0, -2).flatten(-2)


def _train(initial, iterations, lr, objective):
    # Full-batch or deterministic rotating-minibatch Adam without global RNG use.
    params = [p.detach().clone().requires_grad_() for p in initial]
    ms = [torch.zeros_like(p) for p in params]
    vs = [torch.zeros_like(p) for p in params]
    for i in range(iterations):
        loss = objective(params, i)
        grads = torch.autograd.grad(loss, params)
        with torch.no_grad():
            rate = lr * (1 if i < .75*iterations else .3)
            rate *= math.sqrt(1-.999**(i+1))/(1-.9**(i+1))
            for p, g, m, v in zip(params, grads, ms, vs):
                m.lerp_(g, .1)
                v.mul_(.999).addcmul_(g, g, value=.001)
                p.addcdiv_(m, v.sqrt().add_(1.e-8), value=-rate)
    return tuple(p.detach() for p in params)


def _pairs(visible, commands):
    # visible (...,K,4) = current, lag 1, lag 2, reset. Commands include lags.
    lead = visible.shape[:-2]
    ids = torch.eye(K).expand(*lead, K, K)
    slots = torch.cat((visible, ids), -1)
    return torch.cat((slots.unsqueeze(-2).expand(*lead, K, K, 9),
                      slots.unsqueeze(-3).expand(*lead, K, K, 9),
                      commands[..., None, None, :].expand(*lead, K, K, 7)), -1)


def _controls(u):
    pre = F.pad(u, (0, 0, 2, 0))
    flag = torch.zeros_like(u[..., :1])
    flag[:, 0] = 1.
    return torch.cat((u, pre[:, 1:-1], pre[:, :-2], flag), -1)


def _training(start, u, y):
    pre = torch.cat((start.expand(len(y), 3, K), y), 1)
    visible = torch.stack((pre[:, 2:-1], pre[:, 1:-2], pre[:, :-3],
                           start.expand_as(y)), -1)
    return _pairs(visible, _controls(u)), (y-pre[:, 2:-1]).unsqueeze(-1)


def _errors(params, pairs, delta):
    e = (_evaluate(params, pairs)-delta).square()
    # A fixed winner for eight consecutive teacher-forced transitions of one slot.
    return e.mean(1, keepdim=True)


@torch.no_grad()
def _rollout(model, start, u):
    experts, classifier = model
    origin = start.expand(len(u), K)
    x = lag1 = lag2 = origin
    trajectory = []
    for command in _controls(u).unbind(1):
        pairs = _pairs(torch.stack((x, lag1, lag2, origin), -1), command)
        pair = _evaluate(classifier, pairs).argmax(-1, keepdim=True)
        change = _evaluate(experts, pairs).gather(-1, pair).squeeze(-1)
        lag2, lag1, x = lag1, x, (x+change).clamp(-4., 4.)
        trajectory.append(x)
    return torch.stack(trajectory, 1)


class Agent:
    def __init__(self, seed):
        self.gen = torch.Generator(device="cpu").manual_seed(int(seed) % (2**63))
        self.archive = []
        self.bank = None

    @torch.enable_grad()
    def update(self, reset, u, y):
        reset, u, y = map(_tensor, (reset, u, y))
        if (reset.shape, u.shape, y.shape) != ((4, 5), (12, 8, 2), (12, 8, 5)):
            raise ValueError("Unexpected COMET data shape")
        base = reset.mean(0)
        obs = torch.cat((reset, y[:N_TRAIN].flatten(0, 1)))
        self.center = obs.mean(0)
        self.scale = obs.std(0).clamp_min(.12)
        self.start = (base-self.center)/self.scale
        pairs, delta = _training(self.start, u[:N_TRAIN],
                                 (y[:N_TRAIN]-self.center)/self.scale)
        previous = self.bank
        if previous is None:
            previous = _train(_net(self.gen, 20), 40, .025,
                              lambda pars, i: _errors(pars, pairs, delta).mean())
        # Retain a frozen transfer path while updating a separate bank for the stream.
        if self.archive:
            old_x, old_d = (torch.cat(items) for items in zip(*self.archive))
            replay = torch.randint(len(old_x), (98, 3), generator=self.gen)

        def competition(pars, i):
            x, d = pairs, delta
            if self.archive:
                x = torch.cat((pairs, old_x[replay[i]]))
                d = torch.cat((delta, old_d[replay[i]]))
            return _errors(pars, x, d).min(-1).values.mean()

        self.bank = _train(previous, 98, .014, competition)
        init = _net(self.gen, 15)

        def compose(frozen):
            # Hard labels only on training transitions. No label enters a rollout.
            err = _errors(frozen, pairs, delta)
            labels = err.argmin(-1).repeat_interleave(8, dim=1).flatten()
            def nll(pars, i):
                return F.cross_entropy(_evaluate(pars, pairs).reshape(-1, M*K), labels)
            head = _train(init, 64, .03, nll)
            model = (frozen, head)
            z = _rollout(model, self.start, u[N_TRAIN:])
            mae = (z*self.scale+self.center-y[N_TRAIN:]).abs().mean().item()
            return model, mae, torch.bincount(labels//K, minlength=M).tolist()

        new = compose(self.bank)
        old = compose(previous) if self.archive else new
        use_prior = bool(self.archive) and old[1] <= new[1]
        self.model, err, counts = old if use_prior else new
        self.prior = old[0]
        self.archive.append((pairs, delta))
        return dict(prior_used=use_prior, validation=err, frozen_error=old[1],
                    updated_error=new[1], assignments=counts)

    @torch.no_grad()
    def _predict(self, model, u):
        x = _tensor(u)
        if x.ndim != 3 or x.shape[2] != 2 or not x.shape[1]:
            raise ValueError("Expected a nonempty two-control sequence")
        z = _rollout(model, self.start, x)[:, -1]
        return (z*self.scale+self.center).numpy()

    def predict(self, U):
        return self._predict(self.model, U)

    def predict_prior(self, U):
        return self._predict(self.prior, U)
