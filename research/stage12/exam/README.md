# CWM12-A independent exam

Keep this directory private until predictions are locked. Only paired observations are intended to leave the simulator. The learner seal supplied before design was b537fc66a59cb6ff1fe0346bd70e2dc316de048dd44238cda4a2b4ad0aebc7cf. The exam author had no access to the learner or previous tasks. The seal was supplied by the coordinator and was not independently checked here.

The SHA-256 digest for the generated __init__.py is c784c800f6d770ba4b4f96c126e5080bf6d36a2362e8d522d19f8fbf8e9b731c.

## Interface and streams

make(g) accepts integer g from 0 through 15 and returns a list of fourteen (source, A, B, C) tuples. Each function maps real arrays X of shape (n,8,3) to n clean displacements in mm. Rows are independent and ordered in time within each row. Write X[t] = (a,b,z) with coordinates independently uniform on [-1,1]. Any observation noise belongs to the external experiment.

Each stream is NumPy Generator(PCG64(SeedSequence([0x12C4A761,g,kind,j]))). The kind numbers 1 and 2 use j=0 and are shared by every apparatus A or B in a group. Kinds 3 and 4 use the device's zero-based j for its source and independent C channel respectively. All parameter draws occur during construction. U(l,h) denotes a continuous uniform draw. The code gives draw order.

## Source calibration

Each source reads a,b at the terminal step only. Local coordinates x,y have independent random signs and a random exchange of the two knobs. Independently choose polarity +/-1 and target RMS T from U(2.65,3.42). For raw signal R(x,y), factory calibration uses the uniform square's mean m and standard deviation s by tensor-product 32-point Gauss-Legendre quadrature along each axis. F(a,b) = polarity * T * (R-m)/s. Symmetry of the calibration domain permits computation before sign and exchange. Scaling and zeroing are fixed across all batches.

The first eight devices teach transfer. Devices 8 through 11 have withheld response families. Their physical descriptions are idealized analogies. Parameters p,q,h are independent uniforms on the listed intervals in order.

| j | Device | R | Intervals for p, q, h |
|---|---|---|---|
| 0 | Coupled strain pickup | x+p y+q xy | (.27,.64), (.72,1.24) |
| 1 | Cable extension | sqrt((p+x)^2+(q+y)^2) | (1.25,1.65), (.42,.85) |
| 2 | Orifice flow | (p+x)sqrt(1+q y) | (1.06,1.30), (.69,.91) |
| 3 | Variable-gap capacitor | (x+q)/(1-p y) | (.50,.69), (-.4,.4) |
| 4 | Saturating magnetic pickup | tanh(p(x-q y)) | (1.23,1.85), (.6,1.05) |
| 5 | Thermally activated current | exp(p x+q y)-1 | (.63,.92), (.55,.85) |
| 6 | Hardening elastic spring | real root R+q R^3=x+p y | (.7,1.1), (.92,1.65) |
| 7 | Optical spot overlap | exp(-p((x-q)^2+(y-h)^2)) | (.85,1.6), (.21,.49), (.19,.47) |
| 8 | Telescoping rotating arm | (p+y) sin(h+q x) | (1.16,1.59), (.78,1.24), (.33,.64) |
| 9 | Off-axis dipole field | (x+q)(y+h)/(p^2+(x+q)^2+(y+h)^2)^2.5 | (1.42,1.83), (.12,.39), (.05,.33) |
| 10 | Rounded unilateral contact | (d+sqrt(d^2+h^2))/2 with d=x+p y-q | (.65,1.13), (-.16,.22), (.13,.32) |
| 11 | Rotated quadrupole pickup | cos(p)((x+q)^2-(y+h)^2)+2 sin(p)(x+q)(y+h) | (.29,.86), (.09,.28), (.04,.19) |
| 12 | Linear reference | x+p y | (.46,1.18) |
| 13 | Null | 0 for every channel, no scaling | none |

## A. Valve-driven tracking actuator

Reset piston y to 0. At each of the eight steps let d = F(a,b)-y and advance y by (r0+r1 z)d/sqrt(1+(d/L)^2). The reported lever displacement is H y after the final step. The valve controls the fractional movement, and a flow limit bounds each increment. Draw r0, r1, L, H from U(.38,.52), U(.12,.22), U(7,11), U(1.72,1.90). The fractional step stays between 0 and 1 and always approaches the target.

## B. Inertial flexure

The dial mount is rotated a quarter turn. The force command has a smooth current limit and a drive gain controlled by z. For each unit time interval hold q = (1+D z) S tanh(F(b,-a)/S) constant. Integrate the damped oscillator u''+2 zeta omega u'+omega^2 u=omega^2 q from zero position and velocity through all eight intervals. Output the final u. Draw omega, zeta, D, S from U(.98,1.30), U(.21,.36), U(.20,.46), U(5.8,9.2).

The implementation advances (u-q,u') exactly with exp(-k) [[cos(w)+k h,h],[-omega^2 h,cos(w)-k h]], k = zeta omega, w = sqrt(omega^2-k^2), h = sin(w)/w. It restores q to the position after each update. The position and velocity persist across command changes. This response can overshoot and retain oscillatory contributions from earlier steps.

## C. Independent response

For each active device draw five separate 24-dimensional standard Gaussian vectors, scaling each to norm sqrt(3). Apply them to the flattened history to obtain Y,K,L,M,N. For any two outputs P,Q set E(PQ) = dot(wP,wQ)/3. The unrelated quadratic response is

    T [aY+b(KL-E(KL))+c(MN-E(MN))] / sqrt(a^2+b^2+c^2).

Here a,b,c,T are independently drawn from U(.7,.96), U(.33,.56), U(.18,.42), U(2.25,3.15). There is no reference to F or any common apparatus parameter. C is predictable from its own device-specific observations in principle. Its random coefficients offer no common map from the source. Its response variance is only approximately matched, and marginal distributions may distinguish the channels.

## Verification and limitations

Run python -B check.py from this directory. Verification used NumPy 2.4.6 with default_rng(931742) and 4,096 common histories. It covered all 224 device tuples. It checked dimensions, finite outputs, empty and singleton batches, reversed subsets against reconstructed functions within 1e-12, terminal-only sources and exact zeros for nulls.

| Clean RMS in mm over 208 active devices | Minimum | Median | Maximum |
|---|---:|---:|---:|
| Source | 2.631 | 3.036 | 3.446 |
| A | 2.316 | 2.809 | 3.477 |
| B | 2.088 | 2.599 | 3.324 |
| C | 2.226 | 2.665 | 3.145 |

Replacing all seven earlier steps with an independent history while holding the last step fixed gave minimum standard deviations of the difference of 1.768 mm for A and 2.201 mm for B over 127 pairs for every active device. Maximum absolute empirical correlation of A with B was .724.

A separate source-only sanity check fitted all bivariate monomials of total degree at most three with ridge penalty .025 including intercept. Each nonlinear device used five trials of 48 uniformly selected calibration rows with independent Gaussian noise of SD .495 mm. Clean RMSE divided by clean standard deviation on the full grid had median .107 and 95th percentile .292. The 48 calibration rows are included in the 4,096-row evaluation pool. The check assumes access to the two relevant input coordinates and does not assess apparatus inference or the sealed learner.

The mechanisms are synthetic, parameterized engineering approximations with fixed initial conditions and a compact input domain. Apparatus behavior is only tested for eight steps. Variations of each apparatus between groups remain in the same model family. Unseen families can share local polynomial behavior with teaching responses. These tests do not establish performance on arbitrary physical systems.
