# Trial F fixtures

Learner lock recorded before design
`dc042aeeb2c7cf885fb39cc83faca8c22fb891be269210149c4ee59e1301c77e`.

Each of the eight commands sets a pin displacement in mm through the supplied
source. Each history starts from a fresh apparatus. The source reads only the
last command, so the fixture presents each command as a separate reading.

## Slotted link

A pin drives a sliding yoke through a slot. Light friction holds the yoke
still while the pin moves freely inside the slot. Contact with either wall
pushes the yoke just far enough to keep the pin inside. Starting at zero,
the yoke position after each stroke is its previous position clipped to
the pin position plus or minus the half-clearance (0.70–1.40 mm). A lever
multiplies the final displacement by 1.17–1.32. Reversing the drive takes
up the slack before the yoke moves again.

## Differential pneumatic manifold

A pressure regulator charges eight equal-volume sample cells in turn.
Its gauge pressure in units of the supply swing is tanh(displacement / span),
with span 5.5–9.0 mm. A common positive bias keeps absolute pressure positive.
The first 3, 4 or 5 cells form the reference bank and the rest form the
test bank. Connecting cells within each bank at equal temperature gives
their mean pressure. A differential diaphragm reads test minus reference,
canceling the bias. Its readout in mm multiplies this difference by the
span and a gain of 1.05–1.19, divided by the square root of the sum of
the reciprocal bank sizes. This compensates for averaging independent
small strokes. Permuting strokes within either bank preserves its reading.

NumPy's default generator seeded by the integer group number supplies one
set of fixture parameters shared by all devices. Both fixtures return
exact zero for a zero source. The original source and independent callable
pass through unchanged.
