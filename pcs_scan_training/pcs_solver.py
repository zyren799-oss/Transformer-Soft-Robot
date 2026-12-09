"""NumPy/SciPy chain-rule PCS with a linear-elastic NiTi backbone."""

import math

import numpy as np
from numba import njit
from scipy.optimize import root

L = 0.027
NOMINAL_E_PA = 80e9
NOMINAL_NU = 0.30
E = NOMINAL_E_PA
NU = 0.33  # Datasheet reference, not measured on the 0429 wire.
R = 0.0006
TENDON_EA = 1.5e9 * math.pi * 0.00045**2 / 4


def backbone_stiffness(young_modulus_pa, poisson_ratio):
    ei = young_modulus_pa * math.pi * R**4 / 4
    return np.tile([ei, ei, ei / (1 + poisson_ratio)], 10) * L


@njit(cache=True)
def hat(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


BASIS = np.array([hat(v) for v in np.eye(3)])
I = np.eye(3)


@njit(cache=True)
def kinematics(x, holes, pull, stiffness, tendon_ea):
    pos = np.zeros((11, 3))
    rot = np.zeros((11, 3, 3))
    rot[0] = I
    # Track derivatives in the base frame for each curvature component.
    dp = np.zeros((30, 3))
    dr = np.zeros((30, 3, 3))
    d_old = np.zeros((30, 3))
    old = holes[0].copy()
    dlength = np.zeros(30)
    length = 0.
    residual = x * stiffness
    for i in range(10):
        u = x[3*i:3*i+3] * L
        H = hat(u)
        H2 = H @ H
        t2 = u @ u
        if t2 < 1e-4:
            a = 1 - t2/6 + t2*t2/120 - t2**3/5040
            b = .5 - t2/24 + t2*t2/720 - t2**3/40320
            c = 1/6 - t2/120 + t2*t2/5040 - t2**3/362880
            da = -1/3 + t2/30 - t2*t2/840
            db = -1/12 + t2/180 - t2*t2/6720
            dc = -1/60 + t2/1260 - t2*t2/60480
        else:
            t = math.sqrt(t2)
            a = math.sin(t)/t
            b = (1-math.cos(t))/t2
            c = (1-a)/t2
            da = (math.cos(t)-a)/t2
            db = (a-2*b)/t2
            dc = (-da-2*c)/t2
        q = I + a*H + b*H2
        v = (I + b*H + c*H2)[:, 2].copy() * L
        r = rot[i]
        for j in range(3*i):
            dp[j] += dr[j] @ v
            dr[j] = dr[j] @ q
        for j in range(3):
            D = BASIS[j]
            D2 = D @ H + H @ D
            dq = da*u[j]*H + a*D + db*u[j]*H2 + b*D2
            dv = (db*u[j]*H + b*D + dc*u[j]*H2 + c*D2)[:, 2].copy()
            dp[3*i+j] = (r @ dv) * L**2
            dr[3*i+j] = (r @ dq) * L
        pos[i+1] = pos[i] + r @ v
        rot[i+1] = r @ q
        hole = holes[i+1]
        new = pos[i+1] + rot[i+1] @ hole
        delta = new - old
        dist = np.linalg.norm(delta)
        length += dist
        for j in range(3*i+3):
            d_new = dp[j] + dr[j] @ hole
            dlength[j] += delta @ (d_new - d_old[j]) / dist
            d_old[j] = d_new
            residual[j] -= 0.002 * 9.81 * dp[j, 2]
        old = new
    target = 10*L - pull
    tension = tendon_ea * (length - target) / target
    return residual + tension*dlength, pos, rot, tension


def solve(pull_mm, angles_deg, initial=None, *, young_modulus_pa=E, poisson_ratio=NU, tendon_ea_n=TENDON_EA):
    if not math.isfinite(young_modulus_pa) or young_modulus_pa <= 0:
        raise ValueError("Backbone Young's modulus must be positive and finite")
    if not -1 < poisson_ratio < 0.5:
        raise ValueError("Isotropic Poisson ratio must be between -1 and 0.5")
    if not math.isfinite(tendon_ea_n) or tendon_ea_n <= 0:
        raise ValueError("Tendon axial stiffness EA must be positive and finite")
    stiffness = backbone_stiffness(young_modulus_pa, poisson_ratio)
    a = np.deg2rad(np.r_[0, angles_deg])
    holes = 0.008 * np.column_stack((np.cos(a), np.sin(a), np.zeros(11)))
    pull = pull_mm / 1000

    def residual(state):
        return kinematics(state, holes, pull, stiffness, tendon_ea_n)[0]

    guess = np.full(30, 0.1) if initial is None else initial
    result = root(residual, guess, options={"xtol": 1e-10})
    if np.linalg.norm(result.fun) > 1e-8:
        result = root(residual, result.x, method="lm", options={"ftol": 1e-12})
    residual_vec, positions, rotations, tension = kinematics(result.x, holes, pull, stiffness, tendon_ea_n)
    return result.x, positions, rotations[:, :, 2], tension, np.linalg.norm(residual_vec)
