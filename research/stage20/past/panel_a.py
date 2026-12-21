"""Resettable fixtures for torsion tests. One sample is one unit of time."""

import numpy as np


def make(g):
    """Return the eleven terminal readouts in panel order."""
    scale = 1.0 + 0.035 * (g - 3.5)
    drag = 1.0 + 0.045 * ((3 * g) % 8 - 3.5)
    arm = 1.0 + 0.04 * ((5 * g) % 8 - 3.5)

    def bank(u, width):
        return np.zeros((width, u.shape[0]), dtype=float)

    def torsion(cam=False, frame=0, set_rubber=False, gain=1.0):
        # Two coupled torsion beams on elastomer bushings. Each bushing
        # has a relaxing rest angle, invisible to the optical encoders.
        # Frame constants: grounding springs, link, drag, rubber, creep.
        ka, kb, link, da, db, kr, rate = (
            (0.23, 0.34, 0.10, 0.23, 0.29, 0.17, 0.075),
            (0.64, 0.16, 0.23, 0.38, 0.20, 0.09, 0.21),
            (0.76, 0.12, 0.18, 0.34, 0.19, 0.21, 0.10),
        )[frame]

        def read(u):
            a, b, va, vb, ra, rb = bank(u, 6)
            if set_rubber:
                ra.fill(6.3 * arm)
                rb.fill(-5.4)
            for x, y in u.transpose(1, 2, 0):
                # Crossed cam followers or direct push rods. All input
                # dependence is confined to this pair of applied moments.
                if cam:
                    ma = -1.05 * np.tanh(1.35 * y + 0.30 * x)
                    mb = arm * (0.82 * x - 0.24 * y + 0.30 * x * y)
                else:
                    ma = 0.86 * x + 0.23 * y
                    mb = arm * (0.81 * y - 0.18 * x)
                coupling = link * (a - b)
                fa = ka * a + coupling + kr * (a - ra)
                fb = kb * b - coupling + kr * (b - rb)
                va = (1 - drag * da) * va + ma - scale * fa
                vb = (1 - drag * db) * vb + mb - scale * fb
                ra = ra + rate * (a - ra)
                rb = rb + rate * (b - rb)
                a, b = a + va, b + vb
            # Angle and rate encoders, plus an optical twist gauge.
            return np.column_stack((a, b, 1.45 * gain * va, 1.45 * vb,
                                    0.83 * (a - b)))

        return read

    def snap_fixture(reversed_shoe=False):
        # A small overdamped pilot flexure drives a two-stop detent.
        # The shoe follows the detent through a compliant seat. It changes
        # both the preferred angle and the effective radius of a spring.
        def read(u):
            pilot, seat, a, va, b, vb = bank(u, 6)
            stop = np.full_like(pilot, -1.0)
            seat.fill(-1.0)
            for x, y in u.transpose(1, 2, 0):
                pilot = (1 - 0.32 * drag) * pilot + 0.92 * x - 0.62 * y
                stop = np.where(pilot > 0.74 * scale, 1.0,
                                np.where(pilot < -0.66 * scale, -1.0, stop))
                seat = seat + 0.52 * (stop - seat)
                if reversed_shoe:
                    offset, radius = -1.45 * seat, 0.86 - 0.44 * seat
                else:
                    offset, radius = 1.35 * seat, 0.86 + 0.44 * seat
                # The link energy is proportional to (a - radius*b - offset)^2.
                torque = 0.32 * scale * (a - radius * b - offset)
                va = (1 - 0.33 * drag) * va + 0.80 * x - 0.22 * a - torque
                vb = (1 - 0.28 * drag) * vb + 0.73 * arm * y - 0.25 * b + radius * torque
                a, b = a + va, b + vb
            return np.column_stack((a, b, 1.8 * va, 1.8 * vb, 0.73 * (a - b)))

        return read

    def diaphragm(u):
        # A pair of pneumatic cells with an elastic partition. Pressures
        # are relative to ambient. The connecting orifice resists high flow.
        p, q, wall, lag = bank(u, 4)
        for x, y in u.transpose(1, 2, 0):
            flow = 0.23 * scale * np.tanh(p - q)
            travel = 0.27 * (p - q - 0.92 * wall - 0.18 * (wall - lag))
            lag = lag + 0.13 * (wall - lag)
            wall = wall + travel
            p = (1 - 0.20 * drag) * p + 1.08 * x - flow - 0.23 * travel
            q = (1 - 0.29 * drag) * q + arm * y + flow + 0.23 * travel
        return np.column_stack((1.4 * p, 1.6 * q, 1.65 * wall,
                                0.90 * (p + q), 1.35 * (p - q)))

    a = torsion()
    b = torsion(cam=True, frame=1)
    return (a, b, torsion(set_rubber=True), torsion(gain=1.85),
            torsion(frame=2), torsion(frame=2, set_rubber=True, gain=1.85),
            snap_fixture(), diaphragm, a if g % 2 == 0 else b,
            torsion(cam=True), snap_fixture(reversed_shoe=True))
