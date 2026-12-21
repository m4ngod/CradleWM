"""A small two-axis overhead crane, sampled once per control interval."""
import numpy as np


def make(g):
    # Each installation has its own rail alignment, cable lengths and losses.
    rng = np.random.default_rng(193801 + int(g))
    yaw, trim, wear, length, preload, sensor, play = rng.uniform(-1, 1, 7)
    speed = 1.0 + 0.085 * trim

    def drive(angle, ratio):
        c, s = np.cos(angle), np.sin(angle)
        return speed * np.array([[c, s], [-ratio * s, ratio * c]])

    # Joystick to motor-effort maps. A replacement control box can be mounted
    # at a different angle, with a different second-axis reduction.
    ma = drive(0.22 + 0.16 * yaw, 0.96 - 0.08 * trim)
    mb = drive(-1.13 + 0.16 * yaw, 1.16 + 0.08 * trim)
    mc = drive(0.91 - 0.13 * yaw, 1.01 + 0.07 * trim)
    md = drive(-2.15 + 0.17 * yaw, 0.92 - 0.07 * trim)

    # Each suspension specifies rail drag, squared natural frequency,
    # pendulum rate retention, and motor current retention per interval.
    short = (0.245 + 0.025 * wear, 0.64 + 0.06 * length, 0.81, 0.17)
    long = (0.14 + 0.02 * wear, 0.205 + 0.025 * length, 0.91, 0.54)
    clutch = (0.27 + 0.03 * wear, 0.45 - 0.05 * length, 0.80, 0.26)
    snubber = (0.19 - 0.02 * wear, 0.33 + 0.04 * length, 0.84, 0.11)
    remanence = np.array([0.70 + 0.11 * preload, -0.64 + 0.10 * preload])
    threshold = 0.47 + 0.075 * play

    def plant(mixer, suspension, *, loaded=False, recal=False, latch=0, stop=False):
        drag, spring, retention, lag = suspension
        # Probe units: both carriage speeds, both horizontal payload offsets,
        # and the diagonal relative speed seen by a single optical pickup.
        scale = np.array([1.82, 1.90, 1.36, 1.42, 1.65])
        if recal:
            scale[4] *= 1.94 + 0.025 * sensor

        def run(U):
            effort = np.asarray(U, dtype=float) @ mixer
            n, steps, _ = effort.shape
            v = np.zeros((n, 2))
            x = np.zeros_like(v)
            rate = np.zeros_like(v)
            current = np.zeros_like(v)
            if latch:
                pawl = np.zeros_like(v)
            # A residual preload on the brake release springs is unobservable
            # at rest. It relaxes as soon as the carriage is powered.
            bias = remanence if loaded else None
            for t in range(steps):
                demand = effort[:, t, :]
                if latch:
                    # Opposed detents: only crossing the opposite take-up
                    # threshold changes the selected side. The second rig has
                    # cross-routed return cables on exactly the same detents.
                    pawl = np.where(demand > threshold, 1.0,
                                    np.where(demand < -threshold, -1.0, pawl))
                    pull = pawl if latch == 1 else pawl[:, ::-1]
                    demand = 0.51 * demand + 0.38 * pull
                current = lag * current + (1.0 - lag) * demand
                accel = current - drag * v
                if loaded:
                    accel = accel + bias
                    bias = 0.80 * bias
                if stop:
                    # Quadratic rail drag and compliant travel stops at
                    # the suspension gimbal limit large payload excursions.
                    accel = accel - 0.16 * np.abs(v) * v
                    rate = rate - 0.38 * (x - np.clip(x, -0.88, 0.88))
                # Semi-implicit linearized pendulum in the accelerating
                # rail frame. Coordinates are in scaled engineering units.
                v = v + accel
                rate = retention * rate - spring * x - accel
                x = x + rate
            diag = 0.8 * rate[:, 0] + 0.6 * rate[:, 1]
            # Finite instrument range precedes the output gain calibration.
            raw = np.column_stack((v, x, diag))
            return np.clip(raw, -8.5, 8.5, out=raw) * scale

        return run

    a, b = plant(ma, short), plant(mb, long)
    return [
        a, b,
        plant(ma, short, loaded=True),
        plant(ma, short, recal=True),
        plant(ma, long),
        plant(ma, long, loaded=True, recal=True),
        plant(mc, clutch, latch=1),
        plant(md, snubber, stop=True),
        a if g % 2 == 0 else b,
        plant(mb, short),
        plant(mc, clutch, latch=2),
    ]