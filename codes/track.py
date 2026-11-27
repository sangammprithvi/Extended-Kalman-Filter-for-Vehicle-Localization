"""track.py - builds the test track and the speed profile.

What it does
  * Describes the track as a list of straights and circular arcs (SEGMENTS).
  * Turns that list into curvature kappa(s) along the track as a function of s. s
    here is the track length.
  * Smooths the curvature so that straights and arcs join gently (clothoids).
  * Integrates curvature to get heading psi(s), then position x(s), y(s).
  * Lengthens two straights so that the loop closes exactly.
  * Computes the speed along the track: at most 17 m/s, with limits on
    lateral and forward acceleration.

Main functions
  build_track()        -> track geometry on a fine 1 cm grid
  speed_profile(track) -> speed of the rear axle at each point

Used by sim.py.  Run it on its own to print the track length and lap time.
"""
import numpy as np

# ---------------------------------------------------------------- constants
DS = 0.01             # [m] arc-length resolution of the fine grid
CLOTHOID_LEN = 40.0   # [m] length of the curvature ramps (moving-average window)
WHEELBASE = 2.6       # [m] L, only used to generate the true steering angle
V_MAX = 17.0          # [m/s] speed limit on straights
A_LAT_MAX = 2.5       # [m/s^2] lateral-acceleration limit in curves
A_LON_MAX = 1.0       # [m/s^2] longitudinal acceleration / deceleration limit
V_START = 15.0        # [m/s] flying start (and finish) speed

# Track description: ('S', length_m) or ('A', radius_m, angle_deg); +angle = left.
# Straights listed in CLOSURE_IDX are lengthened to close the loop.
SEGMENTS = [
    ('S', 400.0),          # 0  start / finish straight (open road)
    ('A', 150.0, 90.0),    # 1
    ('S', 300.0),          # 2
    ('A', 90.0, -60.0),    # 3  forest
    ('A', 70.0, 100.0),    # 4  forest
    ('S', 150.0),          # 5  forest
    ('A', 110.0, -50.0),   # 6  forest
    ('A', 60.0, 80.0),     # 7  forest
    ('A', 60.0, -80.0),    # 8  forest
    ('S', 200.0),          # 9
    ('A', 450.0, 40.0),    # 10 tunnel A (curved tunnel)
    ('S', 300.0),          # 11
    ('A', 55.0, 120.0),    # 12 hairpin
    ('S', 900.0),          # 13 tunnel B (long, straight)
    ('A', 130.0, 30.0),    # 14
    ('S', 500.0),          # 15 long straight heading south
    ('A', 100.0, 90.0),    # 16
    ('S', 300.0),          # 17 back to the start
]
CLOSURE_IDX = (0, 15)


def _build_curvature(segments):
    """Piecewise-constant curvature on the fine grid + segment start positions."""
    kap, starts = [], []
    s0 = 0.0
    for seg in segments:
        starts.append(s0)
        if seg[0] == 'S':
            n = int(round(seg[1] / DS))
            kap.append(np.zeros(n))
        else:
            R, ang = seg[1], np.deg2rad(seg[2])
            length = R * abs(ang)
            n = int(round(length / DS))
            kap.append(np.full(n, np.sign(ang) / R))
        s0 += kap[-1].size * DS
    return np.concatenate(kap), np.array(starts)


def _smooth_periodic(k, window):
    """Circular moving average: turns curvature steps into linear ramps."""
    w = int(round(window / DS))
    kk = np.concatenate([k[-w:], k, k[:w]])
    c = np.cumsum(np.concatenate([[0.0], kk]))
    m = (c[w:] - c[:-w]) / w                       # length len(kk) - w + 1
    # centre the window so that the ramp is symmetric about each segment boundary
    off = w // 2
    return m[w - off: w - off + k.size]


def _integrate(kappa):
    """Heading and position by integrating curvature (trapezoid rule)."""
    psi = np.concatenate([[0.0], np.cumsum(0.5 * (kappa[1:] + kappa[:-1]) * DS)])
    c, s = np.cos(psi), np.sin(psi)
    x = np.concatenate([[0.0], np.cumsum(0.5 * (c[1:] + c[:-1]) * DS)])
    y = np.concatenate([[0.0], np.cumsum(0.5 * (s[1:] + s[:-1]) * DS)])
    return psi, x, y


def build_track():
    """Return the closed track geometry on the fine arc-length grid."""
    segs = [list(s) for s in SEGMENTS]
    for _ in range(3):  # closure is linear in the two lengths: converges in one step
        kap_raw, starts = _build_curvature(segs)
        kap = _smooth_periodic(kap_raw, CLOTHOID_LEN)
        psi, x, y = _integrate(kap)
        gap = np.array([x[-1] - x[0], y[-1] - y[0]])
        if np.linalg.norm(gap) < 1e-6:
            break
        # direction of each closure straight (heading in its middle)
        dirs = []
        for i in CLOSURE_IDX:
            mid = int((starts[i] + 0.5 * segs[i][1]) / DS)
            dirs.append([np.cos(psi[mid]), np.sin(psi[mid])])
        M = np.array(dirs).T
        dl = np.linalg.solve(M, -gap)
        for i, d in zip(CLOSURE_IDX, dl):
            segs[i][1] += d
            if segs[i][1] < 2 * CLOTHOID_LEN:
                raise ValueError('closure made a straight too short')
    s = np.arange(kap.size) * DS
    return dict(s=s, kappa=kap, psi=psi, x=x, y=y, segments=segs,
                seg_starts=starts, length=s[-1] + DS)


def speed_profile(track):
    """Rear-axle speed v(s): curve limit, then forward/backward acceleration passes."""
    kap = track['kappa']
    v = np.minimum(V_MAX, np.sqrt(A_LAT_MAX / np.maximum(np.abs(kap), 1e-9)))
    v[0] = min(v[0], V_START)
    for i in range(1, v.size):                      # acceleration limit
        v[i] = min(v[i], np.sqrt(v[i - 1] ** 2 + 2 * A_LON_MAX * DS))
    v[-1] = min(v[-1], V_START)
    for i in range(v.size - 2, -1, -1):             # deceleration limit
        v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2 * A_LON_MAX * DS))
    return v


if __name__ == '__main__':
    tr = build_track()
    v = speed_profile(tr)
    print('length %.1f m' % tr['length'])
    print('closure gap', tr['x'][-1] - tr['x'][0], tr['y'][-1] - tr['y'][0],
          'heading', np.rad2deg(tr['psi'][-1]))
    for i, sg in enumerate(tr['segments']):
        print(i, sg, 'start s=%.1f' % tr['seg_starts'][i])
    t = np.concatenate([[0], np.cumsum(DS * 0.5 * (1 / v[1:] + 1 / v[:-1]))])
    print('duration %.1f s, mean speed %.2f m/s, vmin %.2f' % (t[-1], tr['length'] / t[-1], v.min()))
