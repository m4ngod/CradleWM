# Matched vector baselines for Stage 24

The experiment uses task-trained vector adaptations of JEPA and COMET and an ensemble of classical system identification specifications. The module adapts the project’s Stage 16 comparison methods to a shared NumPy interface. It is self-contained. The original deep learning projects, vision checkpoints and unpublished data are unnecessary. Report results as measurements of these adaptations.

## Observation contract

`fit(u, y, seed)` consumes n independent reset trajectories with arrays of shape (n, 8, 2) and (n, 8, 5). Each learner assumes a zero reset reading and receives only the supplied actions and noisy five-channel outputs. The assumed measurement standard deviation for the system identification rank cutoff is 0.06. The learners accept any n of three or more. The tested budgets were 3, 12 and 14. The keys of the returned dictionary are `jepa`, `comet` and `sysid`. Each predictor exposes its selection label `choice`, validation score `cv` and open-loop `rollout(u)`. Forecasting returns shape (batch, T, 5) for the requested controls. The training and calibration procedures have no simulator handle, mechanism label, evaluation trajectory or clean test outcome.

Every fitted competitor uses three whole-trajectory validation folds by row number modulo three. Validation forecasts use the control sequence from reset, with loss 0.65 times all-step MAE plus 0.35 times last-step MAE. The three fold losses receive equal weights. Fits use all available paths after selection. The validation scores used for model choice are internal estimates. Final comparisons use the independent evaluation trajectories.

For the two additional source paths, record which method selected those paths. If CradleWM supplies the actions for every estimator, this comparison measures prediction given the same paid observations under its experimental design. It leaves the choice of experimental design fixed. It does not test each alternative with a separately optimized querying policy. The algorithms also differ in parameter count, computation and search space. Training and validation budgets refer to observations.

## Vector JEPA

The precursor is the Stage 16 vector adaptation based on representation prediction in I-JEPA, action conditioning in V-JEPA 2 and a variance floor motivated by VICReg. There is no visual tokenizer. For each observation, the context encoder adds a fixed isometric lift to 0.35 times the output of a learned 5–24–12 SiLU network. A stopped target encoder starts from the same parameters and moves 3% toward the context encoder per update. The action-conditioned predictor is a 32-dimensional tanh recurrence. Its inputs at a step are the two controls, 16 learned nonlinear features of those controls, the visible previous observation embedding and a visibility bit. The reset embedding initializes the hidden state.

Four masks expose prefixes of lengths 0, 0, 2 and 5. The objective averages squared latent error on withheld suffixes. It adds a consistency term weighted 0.08 comparing the last two masked predictions against the first open-loop replica, and a context standard-deviation floor of 0.35 weighted 0.1. AdamW uses decay 0.012, global gradient norm cap 1 and step size 0.013 followed by 0.004 after 108 steps. Checkpoints 0, 20, 48, 88, 124 and 160 compete by open-loop validation error. Each uses a centered ridge probe with penalty 0.16 from the predicted representation to measured readings. No decoder gradient enters the latent training objective. The chosen update count is applied from the original initialization to all available trajectories. The probe is then refitted. Compared with Stage 16, the worker now uses NumPy with explicit backpropagation, independent seed streams, a known zero reset, three-fold selection and all-data retraining.

## COMET-style competition and composition

The precursor is the Stage 16 adaptation of competition and composition to vector instruments. Each measured channel occupies a slot. Slot identity, three prior readings and reset are paired with the corresponding fields for each possible context slot, two input coordinates over three times and a first-step flag. These 25-dimensional features represent recipient–context pairs. Five independently parameterized experts predict standardized scalar increments using 20 SiLU units and a linear shortcut. Training uses 40 warm-up steps averaging regression error over all pairs. It then uses 98 steps in which the best expert and context per trajectory and recipient slot receive the gradient for eight teacher-forced transitions. During 64 composition steps, the experts remain fixed. Five 15-unit networks score the 25 possible expert–context assignments by cross-entropy against the training winners. Predictions recompute the highest-scoring assignment from forecast history and controls at each time. Standardized forecasts are clipped to the interval [−4, 4].

Warm-up, competition and composition use Adam with respective initial rates 0.025, 0.014 and 0.03 and a final-quarter multiplier of 0.3. The number of updates is fixed. Cross-validation provides the score for comparison to transfer. The model slots are scalar readings, and the generator is action conditioned. Those choices differ from object-centric visual COMET. The transfer protocol uses a frozen source prediction with a new sensor map and a target-only fallback. It replaces the Stage 16 replay and online expert refresh procedure.

## Classical system identification

The 44 local specifications are ported from the internal Stage 16 NumPy implementation. Six finite impulse response models use eight input lags, a linear or quadratic control lift, time-specific offsets and penalties of 0.035, 0.8 and 4. Thirty-two autoregressive models with exogenous inputs use orders 1–4, four lifts from linear to quadratic and penalties 0.05 and 1.25. Six kernel autoregressions use orders one and two and Gaussian widths 0.55, 1.4 and 3. The kernel fits residuals from an affine ridge predictor. The singular-value cutoff for autoregressive coordinates is 1.65 times 0.06 times the square root of the observation count, with at least one coordinate retained. Lagged outputs are measured during fitting and predicted during evaluation. Validation chooses among all 44 specifications. Forecast limits depend only on observed training ranges. The model uses one deterministic zero reset. It can recalibrate a stored response to new sensors.

## Target transfer

`transfer(source_models, u, y, seed, cold=None)` allows only the source predictor from the same algorithm. Every method can retain the unchanged predictor, recalibrate it linearly, recalibrate with the linear features and all 15 unique second-order products of the five forecast readings, or discard it and fit the target locally. JEPA may also fit a new sensor probe directly to the frozen 12-dimensional latent forecast. Each recalibration uses ridge coefficients 0.03, 0.16 and 1.5 with a free intercept. Its validation uses the same three target folds and open-loop loss as local fitting. An unchanged source predictor has no target coefficients and is scored once on all target paths. The minimum score wins and any new readout gets fitted to all target observations.

Supplying `cold=fit(u, y, seed)` avoids duplicate computation and yields the same forecasts as the default. Always pass the result computed on precisely the target data and seed. Source and target measurements can be replayed to the extent encoded in these frozen fits. Raw source trajectories are unnecessary. Reporting both the target-only and transfer performances helps isolate reuse.

## Project reference lineage

These are the citations retained by the original Stage 16 design records.

- Assran et al. [Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture](https://arxiv.org/abs/2301.08243).
- Assran et al. [V-JEPA 2](https://arxiv.org/abs/2506.09985).
- Bardes et al. [VICReg](https://arxiv.org/abs/2105.04906).
- Lei et al. [Compete and Compose](https://arxiv.org/abs/2404.15109).

## Standalone verification

Use the following test in a Python process whose working directory contains `baselines24.py`. The module itself defines the learners. Executing it alone performs an import and syntax check. This separate snippet exercises the actual fits, gradients and transfer on an unrelated nonlinear process. Use one BLAS thread per process and leave assertions enabled. Program timings depend on the host. A single-process development check with CPython 3.13 and NumPy took about 8 s for this snippet, including all three training budgets, two ways of invoking transfer and all gradient checks.

The first part checks centered finite differences in one random direction per parameter block while holding the JEPA target fixed. The second checks the endpoint shapes, finite predictions, prefix consistency, absence of input mutation and identical transfer forecasts with and without a cached cold fit.

~~~python
import numpy as np
import baselines24 as b
r=np.random.default_rng(235)
def directional(f,p,label):
    fx,g=f(p)
    for j in range(len(p)):
        d=r.normal(size=p[j].shape)
        delta=1.e-5/np.linalg.norm(d)
        plus=[x.copy() for x in p]
        minus=[x.copy() for x in p]
        plus[j]+=delta*d
        minus[j]-=delta*d
        diff=(f(plus)[0]-f(minus)[0])/(2*delta)
        np.testing.assert_allclose((d*g[j]).sum(),diff,atol=1.e-6,rtol=5.e-5)
    print('gradient',label,len(p),'OK',flush=True)
n=3
lift,p=b._jinit(2)
target=r.normal(size=(n,8,12))
prefix=r.normal(size=(n,8,5))
u=r.uniform(-1,1,(n,8,2))
cuts=np.array([0,0,2,5])[:,None,None,None]
ii=np.arange(8)[None,None,:,None]
vis=np.broadcast_to((ii>0)&(ii<=cuts),(4,n,8,1))
directional(lambda p:b._jgrad(p,lift,target,prefix,np.tile(u,(4,1,1)),vis,ii>=cuts),p,'jepa')
x=r.normal(size=(n*8*25,25))
task=r.normal(size=(n,8,5,1))
for mode in ['warm','compete','compose']:
    p=b._cinit(r,15)
    if mode=='compose': task=r.integers(0,25,(n,1,5,1))
    directional(lambda p:b._cgrad(x,p,task,mode),p,mode)
from time import perf_counter
tt=perf_counter()
def sensor(n,t=8,alt=False):
    u=r.uniform(-1,1,(n,t,2)); x=np.zeros_like(u)
    for j in range(t):
        a,b=u[:,j].T
        x[:,j]=.64*x[:,j-1]+np.stack((.8*a+.1*a*b,.5*b-.2*a*a),axis=1)
    y=x@np.array([[1.,-.5,0.,.7,1.],[-.7,.4,-1.,.5,.2]])
    return u,(y[:,:,::-1] if alt else y)
def train(n,alt=False):
    u,y=sensor(n,8,alt)
    return u,y+.06*r.normal(size=y.shape)
for n in (12,14,3):
    u,y=train(n,n==3)
    u0,y0=u.copy(),y.copy()
    m=b.fit(u,y,54321)
    assert np.array_equal(u,u0) and np.array_equal(y,y0)
    assert set(m)=={'comet','jepa','sysid'}
    if n==14:
        s=m
    if n==3:
        m2=b.transfer(s,u,y,54321,cold=m)
        m3=b.transfer(s,u,y,54321)
    q,z=sensor(32,32,n==3)
    for k,p in m.items():
        pred=p.rollout(q)
        assert pred.shape==z.shape and np.isfinite(pred).all()
        np.testing.assert_allclose(pred[:,:8],p.rollout(q[:,:8]),atol=1.e-11)
        if n==3:
            np.testing.assert_array_equal(m2[k].rollout(q),m3[k].rollout(q))
            assert m2[k].cv<=m[k].cv
        print(n,k,p.choice,round(p.cv,5),'MAE8',round(abs(pred[:,7]-z[:,7]).mean(),5),'MAE32',round(abs(pred[:,-1]-z[:,-1]).mean(),5),flush=True)
print('PASS',perf_counter()-tt,flush=True)
~~~

