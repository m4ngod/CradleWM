"""Resettable dimensionless models for small craft in a towing basin."""

import numpy as np


def _jets(left, right):
    # Fixed, canted port and starboard waterjets. Include a weak quadratic
    # thrust term and resolve the forces about the centre of flotation.
    a = left * (0.82 + 0.48 * np.abs(left))
    b = right * (0.82 + 0.48 * np.abs(right))
    return a + b, 0.73 * (a - b), b - a


def _steer(power, helm):
    # A steerable stern drive and a bow thruster slaved to the helm.
    bow = 0.87 * helm
    stern = 2.20 * power * np.sin(1.44 * helm)
    return 1.83 * power * np.cos(1.44 * helm), stern + bow, bow - stern


def _launch(k, drive, *, bias=0., gain=1., fast=False, tug=False):
    # Linearised motion at a fixed tow speed. Sway and yaw exchange energy,
    # as do heel angle and scaled roll rate. The trim tank has an unobserved
    # port/starboard pressure imbalance which bleeds off through a restrictor.
    if tug:
        drag, turn, roll, decay, leak = 0.58, -0.46, 0.69, 0.78, 0.76
    else:
        drag, turn, roll, decay, leak = 0.84, 0.18, 0.34, 0.91, 0.933
        if fast:
            # Higher tow speed changes gyroscopic coupling and foil stiffness.
            turn, roll = 0.65, 0.81
    drag += 0.028 * k
    turn *= 1. + 0.19 * k
    roll *= 1. - 0.15 * k
    decay += 0.014 * k
    c, s = (drag + 0.036) * np.array([np.cos(turn), np.sin(turn)])
    d, e = decay * np.array([np.cos(roll), np.sin(roll)])

    def run(u):
        x, y, yaw, heel, rate = np.zeros((5, len(u)))
        tank = np.full(len(u), bias)
        for a, b in u.transpose(1, 2, 0):
            forward, side, moment = drive(a, b)
            x = drag * x + 0.89 * forward
            y, yaw = (c * y + s * yaw + 0.93 * side + 0.18 * tank,
                      c * yaw - s * y + 0.88 * moment + 0.13 * tank)
            kick = 0.91 * side + 0.17 * forward + 0.37 * tank
            heel, rate = d * heel + e * rate + 0.19 * kick, d * rate - e * heel + kick
            tank = leak * tank + 0.16 * side - 0.056 * rate
        return np.column_stack((x, y, gain * (0.80 * yaw), heel, rate))

    return run


def _foils(k, relief):
    # Two tandem hydrofoils with independent incidence actuators. An air
    # cavity forms at high incidence and persists down to a lower threshold.
    # Even after rewetting, the bubbly wake takes time to disperse.
    onset, release = 0.49 + 0.05 * k, 0.16 - 0.025 * k
    a = 0.63 + 0.045 * k
    phase = 0.42 + 0.055 * k
    c, s = 0.89 * np.array([np.cos(phase), np.sin(phase)])
    d, e = 0.855 * np.array([np.cos(1.76 * phase), np.sin(1.76 * phase)])

    def run(u):
        angle, wake = np.zeros((2, len(u), 2))
        dry = np.zeros_like(angle, dtype=bool)
        z, vz, pitch, rate, tension = np.zeros((5, len(u)))
        for cmd in u.transpose(1, 0, 2):
            angle = a * angle + (1. - a) * 1.57 * cmd
            mag = np.abs(angle)
            dry = (mag >= onset) | (dry & (mag > release))
            wake = 0.64 * wake + 0.36 * dry
            # A pressure-operated auxiliary flap on the second hull
            # overcompensates the loss of lift and unloads the tow cable.
            if relief:
                lift = angle * (0.87 + 0.92 * wake)
                load = 0.90 * mag - 1.65 * wake
            else:
                lift = angle * (1.43 - 1.10 * wake)
                load = 0.55 * mag + 1.15 * wake
            heave = 0.89 * (lift[:, 0] + lift[:, 1])
            torque = 0.92 * (lift[:, 0] - lift[:, 1])
            z, vz = c * z + s * vz + 0.22 * heave, c * vz - s * z + heave
            pitch, rate = (d * pitch + e * rate + 0.43 * torque,
                           d * rate - e * pitch + 1.22 * torque)
            tension = 0.55 * tension + 0.94 * load.sum(axis=1)
        return np.column_stack((z, vz, pitch, rate, tension))

    return run


def _winch(k):
    # Moored buoy between two compliant lines. Each winch pays out or
    # reels in line with finite motor response. Both lines can go slack.
    motor = 0.64 - 0.08 * k
    stiffness = 0.16 + 0.028 * k

    def run(u):
        left, right, x, v, strain = np.zeros((5, len(u)))
        for a, b in u.transpose(1, 2, 0):
            left = motor * left + 1.19 * a
            right = motor * right + 1.19 * b
            port = np.maximum(x - left, -0.75)
            starboard = np.maximum(-x - right, -0.75)
            v = 0.79 * v + stiffness * (starboard - port)
            x = x + v
            strain = 0.58 * strain + 0.86 * (starboard + port)
        return np.column_stack((left, right, 2.35 * x, 4.35 * v, strain))

    return run


def make(g):
    """Build a matched set of basin trials for a given physical configuration."""
    k = (2 * g - 7) / 7.
    a = _launch(k, _jets)
    b = _launch(k, _steer, tug=True)
    pressure = 2.14 + 0.19 * k
    calibration = 1.68
    return (a, b, _launch(k, _jets, bias=pressure),
            _launch(k, _jets, gain=calibration), _launch(k, _jets, fast=True),
            _launch(k, _jets, bias=pressure, gain=calibration, fast=True),
            _foils(k, False), _winch(k), a if g % 2 == 0 else b,
            _launch(k, _steer), _foils(k, True))
