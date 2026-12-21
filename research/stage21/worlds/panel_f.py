"""Five normalized thermal devices with two reversible heat drives.

Each call starts at ambient equilibrium. Inputs are batches of shape (N,T,2)
and each result is a batch of five terminal transducer voltages. Temperature,
heat capacity, time and sensor gains are in dimensionless bench units.
"""

import numpy as np


def make(g):
    """Build one reproducible panel. A, C, D, R, N share no mutable state."""
    if g not in range(8):
        raise ValueError("panel index must be in 0..7")
    seeds = np.random.SeedSequence([21006, int(g)]).spawn(4)
    a, c, d, n = (np.random.default_rng(s) for s in seeds)
    a_gain, a_leak, a_link = a.uniform(.93, 1.07, 3)
    d_gain, d_speed, d_loss = d.uniform(.92, 1.08, 3)
    n_gain, n_link, n_loss = n.uniform(.92, 1.08, 3)

    # Three capsules have different absorber areas and nucleation thresholds.
    area = np.array([.93, .48, .09]) + c.uniform(-.035, .035, 3)
    drive = np.array([1.12, 1.36, 1.18]) * c.uniform(.93, 1.07, 3)
    latent = np.array([1.50, 2.15, 1.80]) * c.uniform(.92, 1.08, 3)
    melt = np.array([.16, .31, .23]) * c.uniform(.92, 1.08, 3)
    freeze = np.array([.29, .14, .19]) * c.uniform(.92, 1.08, 3)
    contact = np.array([.32, .26, .35]) * c.uniform(.94, 1.06, 3)

    def A(u):
        """Two metal fins with a weak conductive link and linear cooling."""
        u = np.asarray(u, dtype=float)
        x = y = np.zeros(len(u))
        for left, right in u.transpose(1, 2, 0):
            exchange = .16 * a_link * (x - y)
            x = (1 - .31*a_leak)*x - exchange + a_gain*left
            y = (1 - .25*a_leak)*y + exchange + .92*a_gain*right
        # Thermopile bridges across the fins and a weakly curved thermistor.
        return np.column_stack((1.35*x + .38*y, 1.21*y - .42*x,
                                .88*(x - y), .78*(x + y),
                                1.43*np.tanh(.55*x - .91*y)))

    def capsule_flux(u):
        """Heat leaving the two contacts of each phase-change capsule.

        The solid and liquid phases wet opposite contacts. Latent energy
        survives in the fraction liquid even when both heat fluxes vanish.
        A dead band separates melting and freezing. Each conversion uses
        at most the available superheat or undercooling, conserving sensible
        plus latent energy before heat is discharged to the two cold plates.
        """
        u = np.asarray(u, dtype=float)
        temp = ql = qr = np.zeros((len(u), 3))
        liquid = np.full_like(temp, .5)
        for left, right in u.transpose(1, 2, 0):
            temp = temp + drive * (area*left[:, None] + (1-area)*right[:, None])
            hot = np.maximum(temp - melt, 0.)
            cold = np.maximum(-temp - freeze, 0.)
            change = .94 * ((1-liquid)*hot/(latent+hot) - liquid*cold/(latent+cold))
            liquid = liquid + change
            temp = temp - latent*change
            ql = (.032 + contact*liquid) * temp
            qr = (.046 + .86*contact*(1-liquid)) * temp
            temp = temp - ql - qr
        return ql.T, qr.T

    def C(u):
        """Heat-flux bridges mounted on the two segmented cold plates."""
        (l0, l1, l2), (r0, r1, r2) = capsule_flux(u)
        return np.column_stack((6*l0 + 3*l1 - 2*r2, 7*r2 + 2*r1 - 2*l0,
                                6*(l1 - r1) + 3*(l2 - r0),
                                5*(r0 - l2) + 2*(l0 - r2),
                                1.8*np.tanh(3*(l0 + r1 + l2))))

    def D(u):
        """Resistive heater with forced cooling and a fan with inertia.

        Squared current sets dissipation. The second drive sets fan torque.
        Bridges subtract the nominal heating at mean squared current 1/3.
        """
        u = np.asarray(u, dtype=float)
        fan = core = shell = np.zeros(len(u))
        for current, torque in u.transpose(1, 2, 0):
            fan = fan + .39*d_speed*(torque - fan)
            transfer = .29*(core - shell)
            exhaust = d_loss*(.13 + .55*np.abs(fan))*shell
            core = .88*core + d_gain*(current**2 - 1/3) - transfer
            shell = shell + transfer - exhaust
        flow = (1 + 1.6*fan)*shell
        return np.column_stack((2.6*(core - shell), 4*flow + core,
                                2.2*fan + 1.4*core, 2.1*core - 2.6*fan,
                                2*np.tanh(2*flow - 2.2*fan)))

    def R(u):
        """The same capsules with a different bridge layout and amplifiers."""
        (l0, l1, l2), (r0, r1, r2) = capsule_flux(u)
        return np.column_stack((1.9*np.tanh(4*(r2 - l0 - l1)),
                                6*(r0 + l1) + 2*r1, 6*(l2 + r2 - r0),
                                7*(r1 - l1) + 3*(r2 - l0),
                                1.8*np.tanh(4*(l0 - r2 + r0 - l2))))

    def N(u):
        """Two reservoirs linked by a heat pipe with a preferred direction.

        The link conducts rapidly under forward bias. Radiation to ambient
        increases the effective loss coefficient at high temperature offsets.
        """
        u = np.asarray(u, dtype=float)
        x = y = pipe = np.zeros(len(u))
        for left, right in u.transpose(1, 2, 0):
            x = x + n_gain*(left - .34*right)
            y = y + n_gain*(right + .23*left)
            pipe = n_link*(.22 + .18*np.tanh(3*(x-y)))*(x-y)
            x = x*(1 - n_loss*(.12 + .29*x*x/(1+x*x))) - pipe
            y = y*(1 - n_loss*(.18 + .24*y*y/(1+y*y))) + pipe
        return np.column_stack((1.45*(x-y), 1.21*(x+y), 3.1*pipe - .8*y,
                                1.7*np.tanh(x - 1.2*y + pipe),
                                1.8*np.tanh(1.4*x + .45*y - 1.8*pipe)))

    return A, C, D, R, N
