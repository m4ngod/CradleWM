# Eight-step instruments

Each record starts at mechanical zero and comprises eight settings
`(u_i, v_i, w_i)` with each control in [-1, 1]. The local calibration
`F(a, b)` gives the signed stroke in mm over a nominal drive interval.
The same transducer operates at all eight settings. The readouts assume
ideal mechanics, negligible switching time, no noise and no carryover
between records. An identically zero calibration yields zero on both.

## A. Timed lead screw

A reversible feed advances at a speed proportional to the local stroke.
An eight-slot timing cam progressively lengthens the motor pulses. A trim
control changes the duration of each slot. For i = 0 through 7,

    t_i = base (1 + slope (2i/7 - 1)) (1 + trim w_i)
    A = sum_i t_i F(u_i, v_i)

The pulse duration t_i is measured in nominal intervals. The reading is
net carriage travel in mm, assuming no backlash. Reordering the settings
can change the result.

## B. Double telltale gauge

The second mounting takes v and w as dial settings. The first control
moves a lever fulcrum. A pointer pushes two separate markers outwards.
They hold the greatest positive and negative excursions reached since
reset. A differential gear reads their midpoint, amplified by a fixed ratio.

    p_i = (1 + lever u_i) F(v_i, w_i)
    H = max(0, p_0, ..., p_7)
    L = min(0, p_0, ..., p_7)
    B = gear (H + L) / 2

The output is in mm. A marker stays at zero if the pointer never enters
its half of the scale. Permuting complete settings leaves B unchanged.

## Reproduction

Use Python 3 with NumPy. The only external input is the sequence of device
tuples. The calibration callable reads the first two values of the last
sample in an array of shape (batch, 8, 3). Each readout evaluates the eight
local settings in a single vectorized call with all unused values zero.

For group g from 0 through 15, NumPy default_rng seeded by 431925 + g
draws independent uniform parameters in the following order. All devices
in a group share them.

| Parameter | Lower | Upper |
| --- | ---: | ---: |
| base | 0.31 | 0.36 |
| slope | 0.24 | 0.50 |
| trim | 0.28 | 0.57 |
| lever | 0.32 | 0.53 |
| gear | 1.83 | 2.14 |

Run `python -B selftest.py` here for a synthetic check with 4,096 uniform
records per group. With NumPy 2.4.6 the median RMS over 13 nonzero dummy
transducers and 16 groups was 2.85 mm for A and 2.75 mm for B.
The test also checks zero calibration, preservation of callables, isolated
batches, repeatability, empty inputs and the response to time reversal.
