"""adaptive.py - EKF that learns the GPS noise level while it runs.

Idea
  The paper's filter always assumes 2.5 m GPS noise, even in the forest where
  the real noise is 7 m.  This filter estimates the noise instead.
  It models the GPS noise as R = r * I and picks r at every fix so that the
  average NIS over the last 25 fixes (5 s) equals 2, its expected value.
  The equation for r is solved with Newton's method (see the report).

Safeguards
  floor : r is never below 2.5^2, the open-road value.
  gate  : a fix is used for the estimate only if the filter's own position
          variance is already smaller than r.
  hold  : for HOLD seconds after a tunnel, keep r at the floor.

Methods in run()
  'fixed'  : constant R, as in the paper
  'cm'     : covariance matching (simple closed-form estimate)
  'nis'    : NIS matching (the proposed method)
  'oracle' : the true noise level is given to the filter (best case)

The simple version used in the slides is run(..., method='nis', gate=False, hold=0.0).
"""
from collections import deque
import numpy as np
import sim

R0 = sim.SIG_GPS_OPEN ** 2      # [m^2] floor = open-sky value used by the paper's filter
N_WIN = 25                      # window length in fixes (5 s at 5 Hz)
N_MIN = 5                       # fixes needed before the estimate is used
HOLD = 60.0                     # [s] hold after an outage
NIS_TARGET = 2.0                # E[chi^2_2]


def nis_match(nus, Ms, r_floor=R0, target=NIS_TARGET, tol=1e-10, it_max=100):
    """Solve g(r) = target for r >= r_floor.  Returns (r, number of Newton iterations).

    nus : (n, 2) innovations,  Ms : (n, 2, 2) predicted position covariances H P H^T.
    With M_j = U_j diag(lam_j) U_j^T and c_j = U_j^T nu_j,
        g(r) = mean_j sum_i c_ji^2 / (lam_ji + r),   -g'(r) = mean_j sum_i c_ji^2 / (lam_ji + r)^2.
    """
    lam, U = np.linalg.eigh(Ms)
    c2 = np.einsum('nij,ni->nj', U, nus) ** 2
    r = r_floor
    gr = np.mean(np.sum(c2 / (lam + r), axis=1))
    if gr <= target:                         # consistent (or too cautious) at the floor
        return r_floor, 0
    for it in range(1, it_max + 1):
        hr = np.mean(np.sum(c2 / (lam + r) ** 2, axis=1))
        step = (gr - target) / hr            # Newton step, positive while g(r) > target
        r += step
        gr = np.mean(np.sum(c2 / (lam + r), axis=1))
        if step <= tol * r:
            break
    return r, it


def cov_match(nus, Ms, r_floor=R0):
    """Covariance matching: r = [mean |nu|^2 - mean tr(M)] / 2, floored."""
    r = 0.5 * (np.mean(np.sum(nus ** 2, axis=1)) - np.mean(np.trace(Ms, axis1=1, axis2=2)))
    return max(r, r_floor)


def run(truth, sens, rng, method='nis', n_win=N_WIN, hold=HOLD, gate=True, r_floor=R0):
    """Run the EKF over the whole track with the chosen R strategy.

    The random draws (initial heading) are identical to sim.run_ekf, so method='fixed'
    reproduces the main experiment exactly.
    """
    K = truth['K']
    Qu = np.diag([sim.SIG_V ** 2, sim.SIG_STEER ** 2, sim.SIG_GYRO ** 2])
    X0 = [sens['gps'][0, 0], sens['gps'][0, 1],
          truth['psi'][0] + sim.SIG_PSI0 * rng.standard_normal()]
    P0 = np.diag([R0, R0, sim.SIG_PSI0 ** 2])
    ekf = sim.EKF(X0, P0, Qu, R0 * np.eye(2))

    Xh = np.zeros((K + 1, 3)); Ph = np.zeros((K + 1, 3, 3))
    nis = np.full(K + 1, np.nan); r_used = np.full(K + 1, np.nan)
    Mh = np.full((K + 1, 2, 2), np.nan); used = np.zeros(K + 1, bool)
    nuh = np.full((K + 1, 2), np.nan)
    iters = []
    Xh[0], Ph[0] = ekf.X, ekf.P
    win_nu, win_M = deque(maxlen=n_win), deque(maxlen=n_win)
    gap, hold_left = False, 0
    for k in range(1, K + 1):
        ekf.predict((sens['V'][k], sens['delta'][k], sens['r'][k]))
        if not sens['gps_ok'][k]:
            gap = True
        else:
            if gap:                                   # first fix after an outage
                gap, hold_left = False, int(round(hold / sim.T))
            M = sim.H @ ekf.P @ sim.H.T
            # ---- choose r_k from the past window (causal)
            if method == 'fixed':
                r = R0
            elif method == 'oracle':
                r = (sim.SIG_GPS_FOREST if truth['zone'][k] == sim.FOREST else sim.SIG_GPS_OPEN) ** 2
            elif hold_left > 0 or len(win_nu) < N_MIN:
                r = r_floor
            elif method == 'nis':
                r, it = nis_match(np.array(win_nu), np.array(win_M), r_floor)
                iters.append(it)
            elif method == 'cm':
                r = cov_match(np.array(win_nu), np.array(win_M), r_floor)
            else:
                raise ValueError(method)
            ekf.R = r * np.eye(2)
            nu, _, e = ekf.update(sens['gps'][k])
            nis[k], r_used[k], Mh[k], nuh[k] = e, r, M, nu
            # ---- admit this fix to the window?
            if hold_left > 0:
                hold_left -= 1
            elif (not gate) or np.trace(M) / 2.0 < r:
                win_nu.append(nu); win_M.append(M); used[k] = True
        Xh[k], Ph[k] = ekf.X, ekf.P
    return dict(X=Xh, P=Ph, nis=nis, r=r_used, M=Mh, nu=nuh, used=used, iters=np.array(iters))
