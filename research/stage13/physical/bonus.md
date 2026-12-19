# Mechanical fixtures

Each row starts at rest and centered. Each input is held for one time
interval. Both instruments report signed displacement in millimeters
at the end of every interval. A draw fixes the physical parameters for
all rows and subsequent calls.

## Spring-driven carriage

The command sets the position of one end of a spring. The other end
pulls a sliding mass whose dashpot is attached to the stationary frame.
The displacement y obeys

    y'' + 2 zeta omega y' + omega² (y - x) = 0.

The update propagates position and velocity exactly over each hold.
The carriage can coast through the commanded position and ring after
a reversal. Positive damping keeps its response bounded. Each draw
changes the natural frequency and damping ratio.

## Hydraulic diaphragm accumulator

A mechanical pressure regulator converts command displacement into a
pressure change about a positive preload. A spring-loaded diaphragm
stores fluid and provides a pressure proportional to its deflection
about center. Opposing check valves route inflow and outflow through
different metering orifices. In the negligible-inertia limit, orifice
flow scales with the square root of the pressure difference.

With e = gain x - y, the diaphragm moves at

    y' = 2 rate sign(e) sqrt(abs(e)).

The square root of the remaining distance decreases linearly to zero
during each hold. The diaphragm then stays at equilibrium until the
command changes. It cannot overshoot, and the narrower return jet
makes unloading slower than filling. Each draw changes the regulator
gain and both flow coefficients.
