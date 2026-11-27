"""sim.py - the simulation and the EKF.

Follows Ndjeng Ndjeng et al., "Experimental comparison of Kalman filters
for vehicle localization", IEEE IV 2009.

What it does
  * make_truth()   : drives the vehicle around the track and records its
                     true position, heading and inputs every T = 0.2 s.
                     Also marks each sample as open road, forest or tunnel.
  * make_sensors() : adds noise to make the odometer, steering and gyro
                     readings, and the GPS fixes.  GPS noise (per axis) is
                     2.5 m on open road and 7 m in the forest.  There is no GPS in tunnels.
  * EKF / run_ekf(): the paper's filter.  It predicts with the bicycle model
                     (paper Eq. 18) and corrects with GPS when a fix exists.
  * errors()       : position and heading errors, and the NEES.

Filter set-up
  state  X = [x, y, psi]       (position and heading)
  inputs u = [V, delta, r]     (odometer speed, steering angle, yaw rate)
  measurement z = [x, y]       (GPS)
"""
import numpy as np
import track

# ---------------------------------------------------------------- timing
T = 0.2                 # [s] filter period (paper: synchronised output at 5 Hz)

# ---------------------------------------------------------------- sensor noise (true = assumed by EKF)
SIG_V = 0.0056          # [m/s]   odometer speed noise          (paper value)
SIG_GYRO = 0.05         # [rad/s] gyrometer yaw-rate noise      (paper value)
SIG_STEER = 0.005       # [rad]   steering-coder noise          (assumption, not in paper)
SIG_GPS_OPEN = 2.5      # [m]     GPS noise per axis, open sky  (assumption)
SIG_GPS_FOREST = 7.0    # [m]     GPS noise per axis, under trees (assumption, true value only)
SIG_PSI0 = 0.1          # [rad]   initial heading uncertainty   (assumption)

# zone codes
OPEN, FOREST, TUNNEL_A, TUNNEL_B = 0, 1, 2, 3
ZONE_NAMES = {OPEN: 'open road', FOREST: 'forest', TUNNEL_A: 'tunnel A', TUNNEL_B: 'tunnel B'}


# ================================================================ ground truth
def make_truth():
    """Sample the kinematic-bicycle ground truth at the filter rate.

    Returns a dict with, for k = 0..K:
      t, s, x, y, psi                       true state of the rear-axle mid-point
      V_bar, delta_bar, r_bar   (k >= 1)    inputs averaged over (t_{k-1}, t_k]
      v_r, V, delta, r, kappa               instantaneous values (for plots)
      zone                                  OPEN / FOREST / TUNNEL_A / TUNNEL_B
    """
    tr = track.build_track()
    v = track.speed_profile(tr)                      # rear-axle speed v_r(s)
    s, kap, psi, x, y = tr['s'], tr['kappa'], tr['psi'], tr['x'], tr['y']
    delta = np.arctan(track.WHEELBASE * kap)          # front-wheel steering angle
    ds = track.DS

    def cumtrapz(f):
        return np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * ds)])

    t_of_s = cumtrapz(1.0 / v)                         # time            t(s)
    Sf = cumtrapz(1.0 / np.cos(delta))                 # front-wheel path length
    Dint = cumtrapz(delta / v)                         # integral of delta dt

    K = int(np.floor(t_of_s[-1] / T))
    tk = np.arange(K + 1) * T
    sk = np.interp(tk, t_of_s, s)
    interp = lambda f: np.interp(sk, s, f)

    out = dict(t=tk, s=sk, x=interp(x), y=interp(y), psi=interp(psi),
               v_r=interp(v), kappa=interp(kap), delta=interp(delta))
    out['V'] = out['v_r'] / np.cos(out['delta'])
    out['r'] = out['v_r'] * out['kappa']
    Sfk, Dk = interp(Sf), interp(Dint)
    out['V_bar'] = np.concatenate([[np.nan], np.diff(Sfk) / T])
    out['delta_bar'] = np.concatenate([[np.nan], np.diff(Dk) / T])
    out['r_bar'] = np.concatenate([[np.nan], np.diff(out['psi']) / T])

    # zones, defined by arc length along the track
    st, segs = tr['seg_starts'], tr['segments']
    seg_end = lambda i: st[i] + (segs[i][1] if segs[i][0] == 'S'
                                 else segs[i][1] * np.deg2rad(abs(segs[i][2])))
    zones = {FOREST: (st[3], seg_end(8)),
             TUNNEL_A: (st[10], seg_end(10)),
             TUNNEL_B: (st[13], seg_end(13))}
    zone = np.full(K + 1, OPEN)
    for z, (a, b) in zones.items():
        zone[(sk >= a) & (sk <= b)] = z
    out['zone'] = zone
    out['zone_s'] = zones
    out['track'] = tr
    out['K'] = K
    return out


# ================================================================ sensors
def make_sensors(truth, rng, gps_mode='white', gm_tau=60.0, gm_sigma=2.0, gm_white=1.0,
                 sig_gyro=SIG_GYRO):
    """Noisy proprioceptive inputs and GPS fixes for one run.

    gps_mode = 'white': z = p + N(0, sigma_zone^2 I)            (main experiment)
    gps_mode = 'gm'   : z = p + b_k + N(0, gm_white^2 I), with b_k a first-order
                        Gauss-Markov error (time constant gm_tau, std gm_sigma),
                        and the extra forest noise added on top.  (sensitivity study)
    In tunnels there is no GPS fix (NaN).
    """
    K = truth['K']
    n = K + 1
    V = truth['V_bar'] + SIG_V * rng.standard_normal(n)
    dl = truth['delta_bar'] + SIG_STEER * rng.standard_normal(n)
    r = truth['r_bar'] + sig_gyro * rng.standard_normal(n)

    zone = truth['zone']
    p = np.stack([truth['x'], truth['y']], axis=1)
    if gps_mode == 'white':
        sig = np.where(zone == FOREST, SIG_GPS_FOREST, SIG_GPS_OPEN)
        z = p + sig[:, None] * rng.standard_normal((n, 2))
    elif gps_mode == 'gm':
        a = np.exp(-T / gm_tau)
        b = np.zeros((n, 2))
        b[0] = gm_sigma * rng.standard_normal(2)
        q = gm_sigma * np.sqrt(1.0 - a * a)
        for k in range(1, n):
            b[k] = a * b[k - 1] + q * rng.standard_normal(2)
        extra = np.where(zone == FOREST,
                         np.sqrt(SIG_GPS_FOREST ** 2 - SIG_GPS_OPEN ** 2), 0.0)
        z = p + b + gm_white * rng.standard_normal((n, 2)) + extra[:, None] * rng.standard_normal((n, 2))
    else:
        raise ValueError(gps_mode)
    in_tunnel = (zone == TUNNEL_A) | (zone == TUNNEL_B)
    z[in_tunnel] = np.nan
    return dict(V=V, delta=dl, r=r, gps=z, gps_ok=~in_tunnel)


# ================================================================ EKF (paper Table I)
def f_process(X, u):
    """Paper Eq. (18): kinematic bicycle, mid-point heading."""
    x, y, psi = X
    V, dl, r = u
    th = psi + 0.5 * T * r
    return np.array([x + V * T * np.cos(th) * np.cos(dl),
                     y + V * T * np.sin(th) * np.cos(dl),
                     psi + r * T])


def jacobians(X, u):
    """A = df/dX and W = df/dw (noise enters additively on the inputs u)."""
    _, _, psi = X
    V, dl, r = u
    th = psi + 0.5 * T * r
    c, s, cd, sd = np.cos(th), np.sin(th), np.cos(dl), np.sin(dl)
    A = np.array([[1.0, 0.0, -V * T * s * cd],
                  [0.0, 1.0, V * T * c * cd],
                  [0.0, 0.0, 1.0]])
    W = np.array([[T * c * cd, -V * T * c * sd, -0.5 * V * T * T * s * cd],
                  [T * s * cd, -V * T * s * sd, 0.5 * V * T * T * c * cd],
                  [0.0, 0.0, T]])
    return A, W


H = np.array([[1.0, 0.0, 0.0],
              [0.0, 1.0, 0.0]])


class EKF:
    def __init__(self, X0, P0, Qu, R):
        self.X = np.array(X0, dtype=float)
        self.P = np.array(P0, dtype=float)
        self.Qu = Qu          # covariance of the input noise w = [w_V, w_delta, w_r]
        self.R = R            # GPS noise covariance (V_v = I because h is linear)

    def predict(self, u):
        A, W = jacobians(self.X, u)                 # evaluated at X_{k-1|k-1}
        self.X = f_process(self.X, u)
        self.P = A @ self.P @ A.T + W @ self.Qu @ W.T

    def update(self, z):
        innov = z - H @ self.X
        S = H @ self.P @ H.T + self.R
        Sinv = np.linalg.inv(S)
        K = self.P @ H.T @ Sinv
        self.X = self.X + K @ innov
        self.P = (np.eye(3) - K @ H) @ self.P      # paper's form
        return innov, S, float(innov @ Sinv @ innov)


def run_ekf(truth, sens, rng, sig_gyro_filter=SIG_GYRO, r_gps=SIG_GPS_OPEN):
    """Run the EKF over the whole track.  rng is used only for the initial heading."""
    K = truth['K']
    Qu = np.diag([SIG_V ** 2, SIG_STEER ** 2, sig_gyro_filter ** 2])
    R = r_gps ** 2 * np.eye(2)
    # initialisation from the first (low-cost) GPS fix, as in the paper
    X0 = [sens['gps'][0, 0], sens['gps'][0, 1],
          truth['psi'][0] + SIG_PSI0 * rng.standard_normal()]
    P0 = np.diag([r_gps ** 2, r_gps ** 2, SIG_PSI0 ** 2])
    ekf = EKF(X0, P0, Qu, R)

    Xh = np.zeros((K + 1, 3)); Ph = np.zeros((K + 1, 3, 3))
    nis = np.full(K + 1, np.nan); innov = np.full((K + 1, 2), np.nan)
    Xh[0], Ph[0] = ekf.X, ekf.P
    for k in range(1, K + 1):
        u = (sens['V'][k], sens['delta'][k], sens['r'][k])
        ekf.predict(u)
        if sens['gps_ok'][k]:
            iv, _, e = ekf.update(sens['gps'][k])
            innov[k], nis[k] = iv, e
        Xh[k], Ph[k] = ekf.X, ekf.P
    return dict(X=Xh, P=Ph, nis=nis, innov=innov)


# ================================================================ errors
def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def errors(truth, res):
    ex = res['X'][:, 0] - truth['x']
    ey = res['X'][:, 1] - truth['y']
    epsi = wrap(res['X'][:, 2] - truth['psi'])
    e = np.stack([ex, ey, epsi], axis=1)
    Pinv = np.linalg.inv(res['P'])
    nees = np.einsum('ki,kij,kj->k', e, Pinv, e)
    Ppinv = np.linalg.inv(res['P'][:, :2, :2])
    nees_pos = np.einsum('ki,kij,kj->k', e[:, :2], Ppinv, e[:, :2])
    return dict(ex=ex, ey=ey, epsi=epsi, eucl=np.hypot(ex, ey), nees=nees, nees_pos=nees_pos)
