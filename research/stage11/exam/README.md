# Stage 11 independent exam

The simulator was designed after receipt of the learner seal
`ff39f9e742083ed8757629517fbae03fdc4b5177055ce49d37dd089456727df0`.
The seal was supplied by the coordinator. The designer did not inspect the
learners, the seal file, evaluation data or outcomes. This module adds no
noise, performs no input selection and supplies no auxiliary channels.

## Convention

Each row contains eight instants and three dimensionless drives in [-1,1].
Write T = 8, and denote the selected channel histories by a and b. They are
the first two entries of a fresh random permutation of the three channels
per object. One-channel objects use a alone. Subscripts below run from 1
through T. Each object is reset between rows. Parameters are drawn once per
object and held fixed between source S and target Y. The code seeds NumPy's
default_rng with [0x7116EEA3, g] for each g in 0,...,15. Each nonzero object
has its own gain G uniform on [0.93,1.07]. The equations give (S/G, Y/G) in
mm. Intervals for other parameters denote independent continuous uniforms
except where a discrete choice is specified.

These are idealized synthetic mechanisms. Each readout represents displacement
after calibration, including transducers that respond to force or flow.

## Mechanisms

1. **Spring** (familiar). The common differential extension is
   u = a_T - r b_T, with lever ratio r in [0.55,0.93]. A direct spring gauge
   and a gauge with symmetric slack d in [0.25,0.39] give
   (3.35 u, 5.4 sign(u) max(|u| - d, 0)).
2. **Damper** (familiar). With u_0 = 0 and retention r in [0.32,0.56],
   u_t = r u_(t-1) + (1-r) a_t. Saturating and linear gauges read
   (3.25 tanh(3 u_T), 6.6 u_T). Both use the same state trajectory.
3. **Slider** (recombine). A symmetric cam converts signed b_T into a
   fractional load position p = k |b_T| on a simply supported span,
   with k in [0.76,0.98]. Opposite bearings read the signed load split
   (7.2 a_T (1-p), 8.9 a_T p). Their uncalibrated sum recovers a_T.
4. **Backlash** (recombine). A follower can stay put until a drive exceeds
   its clearance w in [0.33,0.48]. Set u_0 = 0 and project u_(t-1) onto
   [a_t - w, a_t + w] to obtain u_t. A position gauge and a probe measuring
   the remaining relative displacement read (7.4 u_T, 7.2 (a_T - u_T)).
5. **Exchange** (joint). Two crossed paths in a directional correlator
   share a single propagation delay L, drawn uniformly from {1,2}.
   Define f = a_T b_(T-L) and h = k b_T a_(T-L) with path gain
   k in [0.52,0.84]. A summing receiver and directional comparator read
   (6.15 (f + h), 6.15 (f - h)). The channel paired with the earlier
   sample determines the sign in the second receiver. Each raw product
   uses two levels. There is no differencing of either input.
6. **Valve** (joint). A controlled mixing chamber has u_0 = 0, aperture
   p_t = (1 + k b_t)/2 with k in [0.70,0.98], transfer
   q_t = p_t (a_t - u_(t-1)), and stored level u_t = u_(t-1) + q_t.
   Gauges read (6.65 u_T, 6.3 q_T). For the old level the multiplier
   changes from 1 - p_T to -p_T. The lag weights depend on the entire
   intervening sequence of valve positions. Both gauges use one state.
7. **Null**. Both clean readouts vanish identically.
8. **Latched** (hidden). The observable pair is
   (4 a_T, 5.3 clip(a_T, -0.56, 0.56)). The two mechanically possible
   states differ by the orientation s in {-1,+1} of a preloaded stop.
   Its interlock releases after eight completed steps. More precisely,
   for any horizon n >= 1 replace T by n in these equations and add
   s * 2 mm * 1[n >= 9] to the calibrated target G times its listed
   readout. For every legal input the added term is exactly zero in
   both states, hence even adaptive legal probing has identical responses.
   At step nine the two possible positions differ by 4 mm for every
   continuation. Orientation has no role in make(g) and is never drawn
   or encoded. The observable target is predictable in principle, while
   the hidden orientation cannot be identified from that prediction.
   No ninth-step evaluation is part of the API.

Under the specified independent symmetric inputs all legal clean readouts
have zero population mean. Negating the full a history reverses the signal
for every nonzero object except the differential spring, for which both
channels are negated. Every state update is row-local and bounded.

## Development check

Run `python -B check.py` from this directory with PYTHONDONTWRITEBYTECODE=1.
The checks use an independent development probe stream, including endpoints,
reordering and singletons. They neither load nor evaluate a learner.
