"""Online vector JEPA. All parameter learning is CPU-only and episode-local.
The learner carries a bank of its own encoders and predictors across episodes.
"""
import copy
import torch
from torch import nn


def _as(x):
    return torch.tensor(x, dtype=torch.float32, device="cpu")


class _Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(5, 24), nn.SiLU(), nn.Linear(24, 12))
        self.register_buffer("lift", torch.linalg.qr(torch.randn(12, 5))[0].T)

    def forward(self, x):
        return x @ self.lift + .35 * self.net(x)


class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = _Encoder()
        self.target = copy.deepcopy(self.enc).requires_grad_(False)
        self.init = nn.Linear(12, 32)
        self.act = nn.Sequential(nn.Linear(2, 16), nn.SiLU())
        self.seq = nn.RNN(2 + 16 + 12 + 1, 32, batch_first=True)
        self.latent = nn.Linear(32, 12)
        nn.init.orthogonal_(self.seq.weight_hh_l0, .85)

    def forward(self, a, e0, seen):
        inp = torch.cat([a, self.act(a), seen], dim=2)
        state = self.init(e0).tanh().unsqueeze(0).contiguous()
        return self.latent(self.seq(inp, state)[0])

    def forecast(self, a, reset):
        z = self.enc(reset).expand(len(a), -1)
        return self(a, z, a.new_zeros((*a.shape[:2], 13)))


def _readout(z, y):
    # The probe is fitted after latent learning and has no gradient to the JEPA.
    z, y = z.flatten(0, 1).double(), y.flatten(0, 1).double()
    x = z - z.mean(0)
    w = torch.linalg.solve(x.T @ x + .16 * torch.eye(z.shape[1], dtype=x.dtype),
                           x.T @ (y - y.mean(0)))
    return w.float(), (y.mean(0) - z.mean(0) @ w).float()


def _decode(z, probe):
    return z @ probe[0] + probe[1]


class Agent:
    def __init__(self, seed):
        self.seed = int(seed)
        self.bank = []

    @torch.no_grad()
    def _select(self, a, y, x0):
        # Candidate transferable dynamics, each with a freshly fitted linear head.
        options = []
        for i, old in enumerate(self.bank):
            z = old.forecast(a, x0)
            pred = _decode(z, _readout(z[:9], y[:9]))
            options.append((float((pred[:9]-y[:9]).square().mean()), i))
        if not options:
            return None
        return min(options)[1]

    def update(self, reset, u, y):
        r, a, y = map(_as, (reset, u, y))
        if r.shape != (4, 5) or a.shape != (12, 8, 2) or y.shape != (12, 8, 5):
            raise ValueError("Expected 4 resets and 12 eight-step action/measurement paths")
        avg = y[:9].mean((0, 1))
        scale = (y[:9]-avg).square().mean().sqrt().clamp_min(.1)
        y = (y-avg)/scale
        x0 = (r.mean(0)-avg)/scale
        prev = self._select(a, y, x0)
        if prev is None:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(self.seed % (2**63))
                net = _Net().cpu()
        else:
            net = copy.deepcopy(self.bank[prev])
        opt = torch.optim.AdamW((p for p in net.parameters() if p.requires_grad), lr=.013,
                                weight_decay=.012, foreach=True)
        # In each replica, expose only the initial segment to the context encoder.
        # Loss is charged on the withheld suffix, with extra mass on full rollouts.
        cuts = torch.tensor([0, 0, 2, 5])[:, None, None, None]
        times = torch.arange(8)[None, None, :, None]
        seen = ((times > 0) & (times <= cuts)).float()
        missing = (times >= cuts).float()
        actions = a[:9].repeat(4, 1, 1)
        src = torch.cat([x0.expand(9, 1, 5), y[:9, :-1]], dim=1)
        best = None
        for step in range(161):
            if step in (0, 20, 48, 88, 124, 160):
                with torch.no_grad():
                    z = net.forecast(a, x0)
                    pred = _decode(z[9:], _readout(z[:9], y[:9]))
                    score = float((pred-y[9:]).abs().mean())
                    if best is None or score < best[0]:
                        best = (score, step, copy.deepcopy(net))
            if step == 160:
                break
            if step == 108:
                opt.param_groups[0]["lr"] = .004
            with torch.no_grad():
                target = net.target(y[:9])
            code = net.enc(src)
            visible = torch.cat([code[None]*seen, seen.expand(-1, 9, -1, -1)], dim=-1)
            pred = net(actions, code[:, 0].repeat(4, 1), visible.flatten(0, 1))
            pred = pred.reshape(4, 9, 8, 12)
            diff = pred-target[None]
            mse = (diff.square() * missing).sum() / (9*12*(8+8+6+3))
            # A trajectory with the observed prefix should give a similar
            # forecast for that suffix to the corresponding open-loop path.
            consistency = ((pred[2:]-pred[:1]).square()*missing[2:]).sum()/(9*12*9)
            std = (code.flatten(0, 1).var(0, unbiased=False)+1e-4).sqrt()
            loss = mse + .08 * consistency + .1 * (.35-std).relu().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for to, fr in zip(net.target.parameters(), net.enc.parameters()):
                    to.lerp_(fr, .03)
        val, step, model = best
        self.bank.append(model)
        with torch.no_grad():
            z = model.forecast(a, x0)
            self.head = _readout(z, y)
            self.center, self.scale, self.x0 = avg, scale, x0
            return dict(archive=len(self.bank), warm_from=prev, step=step,
                        validation=float(val*scale), latent_std=float(z.flatten(0, 1).std(0).mean()),
                        target_std=float(model.target(y).flatten(0, 1).std(0).mean()))

    @torch.no_grad()
    def predict(self, U):
        z = self.bank[-1].forecast(_as(U), self.x0)
        prediction = _decode(z[:, -1], self.head)
        return (prediction*self.scale+self.center).numpy().copy()
