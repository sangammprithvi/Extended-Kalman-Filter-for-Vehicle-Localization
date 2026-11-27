"""run_all.py - main experiments for the report (fixed-R EKF).

What it does
  1. Checks the model: compares the Jacobians with finite differences and
     runs noise-free dead reckoning.
  2. Runs 300 Monte Carlo laps (seeds 1000-1299) and picks a representative
     run (the one with the median average error).
  3. Computes errors, NEES and NIS per zone, and the 95 % consistency bands.
  4. Analyses the exit of tunnel B (the arc-shaped error cloud).
  5. Sensitivity studies: gyro noise level, and slowly varying GPS error.

Outputs
  figures/fig_track.png, fig_eucl.png, fig_mc_rmse.png, fig_banana.png
  generated/table_*.tex    result tables (LaTeX)
  generated/numbers.tex    every number quoted in the report, as LaTeX macros

Run:  python codes/run_all.py   (takes several minutes)
Outputs go to the project folder, one level above codes/.
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import chi2
import sim
import track

# outputs go to figures/ and generated/ in the project folder (one level above codes/),
# whatever folder the script is started from
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_FIG = os.path.join(ROOT, 'figures')
OUT_GEN = os.path.join(ROOT, 'generated')
os.makedirs(OUT_FIG, exist_ok=True)
os.makedirs(OUT_GEN, exist_ok=True)

N_MC = 300                       # Monte Carlo runs, main experiment
N_SENS = 200                     # Monte Carlo runs per sensitivity setting
SEEDS = [1000 + i for i in range(N_MC)]
REC = 10.0                       # [s] recovery window after leaving a degraded zone
GYRO_LIST = [0.05, 0.02, 0.01, 0.005, 0.002]

plt.rcParams.update({'font.size': 9, 'axes.grid': True, 'grid.alpha': 0.3,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'savefig.dpi': 200, 'savefig.bbox': 'tight', 'legend.fontsize': 8,
                     'path.simplify': False})
C_TRUE, C_EKF, C_GPS, C_ENV = '#222222', '#1f5fbf', '#d62728', '#2ca02c'
ZONE_COL = {sim.FOREST: '#8fbf7f', sim.TUNNEL_A: '#9e9e9e', sim.TUNNEL_B: '#5f5f5f'}

NUM = {}                         # macros for the report


def num(name, value, fmt='%.2f'):
    NUM[name] = fmt % value if not isinstance(value, str) else value


# ================================================================ truth and segments
truth = sim.make_truth()
t, K, zone = truth['t'], truth['K'], truth['zone']


def zone_times(z):
    ks = np.where(zone == z)[0]
    return t[ks[0]], t[ks[-1]], ks[0], ks[-1]


ZT = {z: zone_times(z) for z in (sim.FOREST, sim.TUNNEL_A, sim.TUNNEL_B)}
seg = {}
seg['open'] = zone == sim.OPEN
for name, z in (('recF', sim.FOREST), ('recA', sim.TUNNEL_A), ('recB', sim.TUNNEL_B)):
    t1 = ZT[z][1]
    m = (t > t1) & (t <= t1 + REC)
    seg[name] = m
    seg['open'] &= ~m
seg['forest'] = zone == sim.FOREST
seg['tunA'] = zone == sim.TUNNEL_A
seg['tunB'] = zone == sim.TUNNEL_B
seg['all'] = np.ones(K + 1, bool)
SEG_ORDER = ['open', 'forest', 'recF', 'tunA', 'recA', 'tunB', 'recB', 'all']
SEG_LABEL = {'open': 'Open road', 'forest': 'Forest (degraded GPS)',
             'recF': 'Recovery after forest', 'tunA': 'Tunnel A (GPS outage)',
             'recA': 'Recovery after tunnel A', 'tunB': 'Tunnel B (GPS outage)',
             'recB': 'Recovery after tunnel B', 'all': 'Whole track'}
kA_exit, kB_exit = ZT[sim.TUNNEL_A][3], ZT[sim.TUNNEL_B][3]   # last samples inside


def shade(ax, alpha=0.35, label=True):
    for z, (a, b, _, _) in ZT.items():
        ax.axvspan(a, b, color=ZONE_COL[z], alpha=alpha, lw=0,
                   label=sim.ZONE_NAMES[z] if label else None)


# ---- track numbers
tr = truth['track']
num('trackLength', tr['length'], '%.0f')
num('duration', t[-1], '%.1f')
num('nSteps', K, '%d')
num('meanSpeed', tr['length'] / t[-1], '%.1f')
num('vrMin', truth['v_r'].min(), '%.1f')
num('vrMax', truth['v_r'].max(), '%.1f')
num('deltaMaxDeg', np.rad2deg(np.abs(truth['delta']).max()), '%.2f')
num('rMax', np.abs(truth['r']).max(), '%.3f')
for z, nm in ((sim.FOREST, 'Forest'), (sim.TUNNEL_A, 'TunA'), (sim.TUNNEL_B, 'TunB')):
    a, b = truth['zone_s'][z]
    num('len' + nm, b - a, '%.0f')
    num('tStart' + nm, ZT[z][0], '%.1f')
    num('tEnd' + nm, ZT[z][1], '%.1f')
    num('dur' + nm, ZT[z][1] - ZT[z][0] + sim.T, '%.1f')
    num('n' + nm, int((zone == z).sum()), '%d')
num('closureStraight', tr['segments'][0][1], '%.1f')
num('closureStraightB', tr['segments'][15][1], '%.1f')

# ================================================================ verification
rng = np.random.default_rng(0)
mx = 0.0
for _ in range(500):
    X = rng.normal(size=3) * [100, 100, 3]
    u = np.array([rng.uniform(5, 20), rng.uniform(-0.3, 0.3), rng.uniform(-0.5, 0.5)])
    A, W = sim.jacobians(X, u)
    h = 1e-6
    Afd = np.column_stack([(sim.f_process(X + h * e, u) - sim.f_process(X - h * e, u)) / (2 * h) for e in np.eye(3)])
    Wfd = np.column_stack([(sim.f_process(X, u + h * e) - sim.f_process(X, u - h * e)) / (2 * h) for e in np.eye(3)])
    mx = max(mx, np.abs(A - Afd).max(), np.abs(W - Wfd).max())
num('jacErr', mx, '%.1e')

# noise-free dead reckoning with exact interval-averaged inputs
Xdr = np.zeros((K + 1, 3)); Xdr[0] = [truth['x'][0], truth['y'][0], truth['psi'][0]]
one = np.zeros(K + 1)
for k in range(1, K + 1):
    u = (truth['V_bar'][k], truth['delta_bar'][k], truth['r_bar'][k])
    Xdr[k] = sim.f_process(Xdr[k - 1], u)
    Xp = sim.f_process(np.array([truth['x'][k - 1], truth['y'][k - 1], truth['psi'][k - 1]]), u)
    one[k] = np.hypot(Xp[0] - truth['x'][k], Xp[1] - truth['y'][k])
dr_err = np.hypot(Xdr[:, 0] - truth['x'], Xdr[:, 1] - truth['y'])
num('drMax', dr_err.max() * 100, '%.1f')            # cm
num('oneStepMax', one.max() * 1000, '%.2f')          # mm
num('oneStepMean', one[1:].mean() * 1000, '%.3f')    # mm
num('drPsiEnd', abs(Xdr[-1, 2] - truth['psi'][-1]), '%.1e')

# ================================================================ Monte Carlo (main)
def mc(n_runs, seeds, gps_mode='white', sig_gyro=sim.SIG_GYRO, keep=False):
    acc = dict(ex=[], ey=[], epsi=[], eucl=[], nees=[], nees_pos=[], nis=[], P=[], X=[])
    for sd in seeds[:n_runs]:
        rng = np.random.default_rng(sd)
        sens = sim.make_sensors(truth, rng, gps_mode=gps_mode, sig_gyro=sig_gyro)
        res = sim.run_ekf(truth, sens, rng, sig_gyro_filter=sig_gyro)
        er = sim.errors(truth, res)
        for k in ('ex', 'ey', 'epsi', 'eucl', 'nees', 'nees_pos'):
            acc[k].append(er[k])
        acc['nis'].append(res['nis'])
        acc['P'].append(res['P'])
        if keep:
            acc['X'].append(res['X'])
    return {k: np.array(v) for k, v in acc.items() if len(v)}


M = mc(N_MC, SEEDS, keep=True)
rmse_t = np.sqrt((M['eucl'] ** 2).mean(0))
pred_t = np.sqrt((M['P'][:, :, 0, 0] + M['P'][:, :, 1, 1]).mean(0))
psi_rmse_t = np.sqrt((M['epsi'] ** 2).mean(0))
psi_pred_t = np.sqrt(M['P'][:, :, 2, 2].mean(0))
nees_t = M['nees'].mean(0)
neesp_t = M['nees_pos'].mean(0)
nis_t = np.nanmean(M['nis'], axis=0)

# representative run = median whole-track AEE
aee_runs = M['eucl'].mean(1)
i_med = int(np.argsort(aee_runs)[N_MC // 2])
SEED_REP = SEEDS[i_med]
num('seedRep', SEED_REP, '%d')
num('nMC', N_MC, '%d')
num('nSens', N_SENS, '%d')

rng = np.random.default_rng(SEED_REP)
sens = sim.make_sensors(truth, rng)
res = sim.run_ekf(truth, sens, rng)
er = sim.errors(truth, res)
num('psiInitErr', np.rad2deg(abs(res['X'][0, 2] - truth['psi'][0])), '%.1f')
num('posInitErr', er['eucl'][0], '%.2f')
# symmetry / positive definiteness of P over all MC runs
asym = np.abs(M['P'] - np.transpose(M['P'], (0, 1, 3, 2))).max()
mineig = np.linalg.eigvalsh(0.5 * (M['P'] + np.transpose(M['P'], (0, 1, 3, 2)))).min()
num('Pasym', asym, '%.1e')
num('Pmineig', mineig, '%.1e')

# ---- single-run table (paper Table IV style) and MC table
def seg_stats_single():
    rows = []
    for s_ in SEG_ORDER:
        m = seg[s_]
        e = er['eucl'][m]
        nisv = res['nis'][m]; nisv = nisv[~np.isnan(nisv)]
        rows.append((SEG_LABEL[s_], m.sum() * sim.T, e.mean(), e.max(),
                     np.sqrt((er['epsi'][m] ** 2).mean()) * 180 / np.pi,
                     nisv.mean() if nisv.size else np.nan))
    return rows


rows1 = seg_stats_single()
with open(f'{OUT_GEN}/table_single.tex', 'w') as f:
    f.write('\\begin{tabular}{@{}lrrrrr@{}}\n\\toprule\n')
    f.write('Segment & Duration [s] & Mean AEE [m] & Max.\\ error [m] & Heading RMSE [$^\\circ$] & Mean NIS\\\\\n\\midrule\n')
    for r_ in rows1:
        if r_[0] == 'Whole track':
            f.write('\\midrule\n')
        nis_s = '--' if np.isnan(r_[5]) else '%.2f' % r_[5]
        f.write('%s & %.1f & %.3f & %.3f & %.2f & %s\\\\\n' % (r_[0], r_[1], r_[2], r_[3], r_[4], nis_s))
    f.write('\\bottomrule\n\\end{tabular}\n')
for r_, key in zip(rows1, SEG_ORDER):
    tag = {'open': 'Open', 'forest': 'Forest', 'recF': 'RecF', 'tunA': 'TunA', 'recA': 'RecA',
           'tunB': 'TunB', 'recB': 'RecB', 'all': 'All'}[key]
    num('sAEE' + tag, r_[2]); num('sMax' + tag, r_[3])
    if not np.isnan(r_[5]):
        num('sNIS' + tag, r_[5])


def seg_stats_mc(Md, s_):
    m = seg[s_]
    aee = Md['eucl'][:, m].mean(1)
    mxe = Md['eucl'][:, m].max(1)
    rmse = np.sqrt((Md['eucl'][:, m] ** 2).mean())
    pred = np.sqrt((Md['P'][:, m, 0, 0] + Md['P'][:, m, 1, 1]).mean())
    nees = Md['nees'][:, m].mean()
    neesp = Md['nees_pos'][:, m].mean()
    nisv = Md['nis'][:, m]
    nis = np.nanmean(nisv) if np.any(~np.isnan(nisv)) else np.nan
    psi = np.sqrt((Md['epsi'][:, m] ** 2).mean()) * 180 / np.pi
    return dict(aee=aee.mean(), aee_sd=aee.std(ddof=1), max=mxe.mean(), rmse=rmse, pred=pred,
                nees=nees, neesp=neesp, nis=nis, psi=psi, n=m.sum())


MCS = {s_: seg_stats_mc(M, s_) for s_ in SEG_ORDER}
with open(f'{OUT_GEN}/table_mc.tex', 'w') as f:
    f.write('\\begin{tabular}{@{}lrrrrrrr@{}}\n\\toprule\n')
    f.write('Segment & Mean AEE [m] & Mean max.\\ [m] & RMSE [m] & Predicted [m] & Head.\\ RMSE [$^\\circ$] & $\\overline{\\mathrm{NEES}}$ & $\\overline{\\mathrm{NIS}}$\\\\\n\\midrule\n')
    for s_ in SEG_ORDER:
        d = MCS[s_]
        if s_ == 'all':
            f.write('\\midrule\n')
        nis_s = '--' if np.isnan(d['nis']) else '%.2f' % d['nis']
        f.write('%s & %.2f $\\pm$ %.2f & %.2f & %.2f & %.2f & %.2f & %.2f & %s\\\\\n' % (
            SEG_LABEL[s_], d['aee'], d['aee_sd'], d['max'], d['rmse'], d['pred'], d['psi'], d['nees'], nis_s))
    f.write('\\bottomrule\n\\end{tabular}\n')
for s_, tag in (('open', 'Open'), ('forest', 'Forest'), ('recF', 'RecF'), ('tunA', 'TunA'), ('recA', 'RecA'),
                ('tunB', 'TunB'), ('recB', 'RecB'), ('all', 'All')):
    d = MCS[s_]
    num('mAEE' + tag, d['aee']); num('mRMSE' + tag, d['rmse']); num('mPred' + tag, d['pred'])
    num('mNEES' + tag, d['nees']); num('mMax' + tag, d['max']); num('mPsi' + tag, d['psi'])
    num('mNEESp' + tag, d['neesp'])
    if not np.isnan(d['nis']):
        num('mNIS' + tag, d['nis'])

# NEES / NIS acceptance bands (two-sided 95 %)
lo3, hi3 = chi2.ppf([0.025, 0.975], 3 * N_MC) / N_MC
lo2, hi2 = chi2.ppf([0.025, 0.975], 2 * N_MC) / N_MC
num('neesLo', lo3); num('neesHi', hi3); num('nisLo', lo2); num('nisHi', hi2)
num('chiTwoNF', chi2.ppf(0.95, 2)); num('chiTwoNN', chi2.ppf(0.99, 2))
# fraction of open-road time steps whose MC-average NEES / NIS falls inside the band
mo = seg['open']
num('fracNEESin', 100 * np.mean((nees_t[mo] >= lo3) & (nees_t[mo] <= hi3)), '%.0f')
mnis = mo & ~np.isnan(nis_t)
num('fracNISin', 100 * np.mean((nis_t[mnis] >= lo2) & (nis_t[mnis] <= hi2)), '%.0f')
# open road before the forest (no earlier disturbance): the cleanest consistency check
mpre = t < ZT[sim.FOREST][0]
num('neesPre', nees_t[mpre].mean()); num('nisPre', np.nanmean(nis_t[mpre]))
num('fracNEESinPre', 100 * np.mean((nees_t[mpre] >= lo3) & (nees_t[mpre] <= hi3)), '%.0f')
num('rmsePre', np.sqrt((M['eucl'][:, mpre & (t >= 10)] ** 2).mean()))
num('predPre', np.sqrt((M['P'][:, mpre & (t >= 10), 0, 0] + M['P'][:, mpre & (t >= 10), 1, 1]).mean()))
num('neesBeforeA', nees_t[ZT[sim.TUNNEL_A][2] - 1])
mpost = (t > ZT[sim.TUNNEL_B][1] + REC) & (t < 255)
num('neesPostB', nees_t[mpost].mean())
# along-track time constant on a straight (scalar steady-state Kalman filter)
q_al = (sim.SIG_V * sim.T) ** 2
R_g = sim.SIG_GPS_OPEN ** 2
Pm_al = 0.5 * (q_al + np.sqrt(q_al ** 2 + 4 * q_al * R_g))
K_al = Pm_al / (Pm_al + R_g)
num('qAlong', q_al, '%.2e'); num('KAlong', K_al, '%.2e'); num('tauAlong', sim.T / K_al, '%.0f')
num('sigAlongSS', np.sqrt(Pm_al * R_g / (Pm_al + R_g)), '%.3f')
# fraction of time the single-run axis errors are inside +-2 sigma (per segment)
for s_, tag in (('open', 'Open'), ('forest', 'Forest'), ('tunA', 'TunA'), ('tunB', 'TunB')):
    m = seg[s_]
    inx = np.abs(M['ex'][:, m]) <= 2 * np.sqrt(M['P'][:, m, 0, 0])
    iny = np.abs(M['ey'][:, m]) <= 2 * np.sqrt(M['P'][:, m, 1, 1])
    num('inTwoS' + tag, 100 * 0.5 * (inx.mean() + iny.mean()), '%.1f')

# exit statistics of the two tunnels
for kk, tag in ((kA_exit, 'A'), (kB_exit, 'B')):
    num('exitRMS' + tag, rmse_t[kk]); num('exitPred' + tag, pred_t[kk])
    num('exitPsi' + tag, psi_rmse_t[kk] * 180 / np.pi); num('exitPsiPred' + tag, psi_pred_t[kk] * 180 / np.pi)
    num('exitNEES' + tag, nees_t[kk]); num('exitNEESp' + tag, neesp_t[kk])
    num('exitSingle' + tag, er['eucl'][kk])
    num('exitSinglePred' + tag, 2 * np.sqrt(res['P'][kk, 0, 0] + res['P'][kk, 1, 1]))
num('maxNEESafterB', nees_t[kB_exit + 1:kB_exit + 1 + int(REC / sim.T)].max())
num('entryPsiPredB', psi_pred_t[ZT[sim.TUNNEL_B][2] - 1] * 180 / np.pi)
num('openPsiPred', np.median(psi_pred_t[seg['open']]) * 180 / np.pi)
num('openPosPred', np.median(pred_t[seg['open']]))

# time to re-converge after tunnel B: first time RMSE within 10 % of predicted for 2 s
def reconv(kexit):
    n2 = int(2.0 / sim.T)
    ratio = rmse_t / pred_t
    for k in range(kexit + 1, K - n2):
        if np.all(ratio[k:k + n2] < 1.1) and np.all(nees_t[k:k + n2] < hi3):
            return t[k] - t[kexit]
    return np.nan
num('reconvA', reconv(kA_exit), '%.1f')
num('reconvB', reconv(kB_exit), '%.1f')

# ---- along / cross-track analysis at the exit of tunnel B (banana)
def along_cross(k):
    c, s = np.cos(truth['psi'][k]), np.sin(truth['psi'][k])
    al = M['ex'][:, k] * c + M['ey'][:, k] * s
    cr = -M['ex'][:, k] * s + M['ey'][:, k] * c
    return al, cr, c, s


alB, crB, cB, sB = along_cross(kB_exit)
kB0 = ZT[sim.TUNNEL_B][2] - 1                         # last sample with GPS before the tunnel
tt = t[kB0:kB_exit + 1] - t[kB0]
vv = truth['v_r'][kB0:kB_exit + 1]
P0psi = M['P'][:, kB0, 2, 2].mean()
var_psi = P0psi + sim.SIG_GYRO ** 2 * sim.T * tt
bias_theory = -0.5 * np.trapezoid(vv * var_psi, tt)
dist_B = np.trapezoid(vv, tt)
num('alongBiasMC', alB.mean()); num('alongBiasMCse', alB.std(ddof=1) / np.sqrt(N_MC))
num('alongBiasTh', bias_theory)
num('crossStdB', crB.std(ddof=1), '%.1f')
num('distB', dist_B, '%.0f')
num('psiStdTh', np.rad2deg(np.sqrt(var_psi[-1])), '%.2f')
# predicted along-track std in the ESTIMATED heading frame (what the EKF believes)
ch, sh = np.cos(M['X'][:, kB_exit, 2]), np.sin(M['X'][:, kB_exit, 2])
Pk = M['P'][:, kB_exit]
P_al_hat = ch * ch * Pk[:, 0, 0] + 2 * ch * sh * Pk[:, 0, 1] + sh * sh * Pk[:, 1, 1]
P_cr_hat = sh * sh * Pk[:, 0, 0] - 2 * ch * sh * Pk[:, 0, 1] + ch * ch * Pk[:, 1, 1]
al_hat = M['ex'][:, kB_exit] * ch + M['ey'][:, kB_exit] * sh
num('alongHatPredStd', np.sqrt(P_al_hat.mean()))
num('alongHatRMS', np.sqrt((al_hat ** 2).mean()))
num('crossHatPredStd', np.sqrt(P_cr_hat.mean()), '%.1f')
num('neesPsiExitB', np.mean(M['epsi'][:, kB_exit] ** 2 / M['P'][:, kB_exit, 2, 2]))
# along/cross decomposition 10 s after the exit of tunnel B (true-track frame)
kR = kB_exit + int(REC / sim.T)
alR, crR, cR, sR = along_cross(kR)
PR = M['P'][:, kR]
PalR = cR * cR * PR[:, 0, 0] + 2 * cR * sR * PR[:, 0, 1] + sR * sR * PR[:, 1, 1]
PcrR = sR * sR * PR[:, 0, 0] - 2 * cR * sR * PR[:, 0, 1] + cR * cR * PR[:, 1, 1]
num('tRecB', t[kR], '%.1f')
num('recAlongMean', alR.mean()); num('recAlongRMS', np.sqrt(np.mean(alR ** 2)))
num('recAlongPred', np.sqrt(PalR.mean()))
num('recCrossRMS', np.sqrt(np.mean(crR ** 2))); num('recCrossPred', np.sqrt(PcrR.mean()))
num('recPsiNEES', np.mean(M['epsi'][:, kR] ** 2 / PR[:, 2, 2]))
# eigen-decomposition of each run's position covariance at the exit of tunnel B
wB, VB = np.linalg.eigh(M['P'][:, kB_exit, :2, :2])            # ascending eigenvalues
eB = np.stack([M['ex'][:, kB_exit], M['ey'][:, kB_exit]], axis=1)
e_min = np.einsum('ni,ni->n', VB[:, :, 0], eB)
e_maj = np.einsum('ni,ni->n', VB[:, :, 1], eB)
num('minorSigMed', np.median(np.sqrt(wB[:, 0])))
num('minorErrRMS', np.sqrt(np.mean(e_min ** 2)))
num('minorNEES', np.mean(e_min ** 2 / wB[:, 0]), '%.1f')
num('majorSig', np.mean(np.sqrt(wB[:, 1])), '%.1f')
num('majorNEES', np.mean(e_maj ** 2 / wB[:, 1]))
tauB = t[kB_exit] - t[kB0]
vB = dist_B / tauB
Pc0 = np.mean(sB * sB * M['P'][:, kB0, 0, 0] - 2 * cB * sB * M['P'][:, kB0, 0, 1] + cB * cB * M['P'][:, kB0, 1, 1])
var_cross = Pc0 + vB ** 2 * tauB ** 2 * P0psi + vB ** 2 * sim.SIG_GYRO ** 2 * sim.T * tauB ** 3 / 3
num('crossThB', np.sqrt(var_cross), '%.1f'); num('tauB', tauB, '%.1f'); num('vB', vB, '%.2f')
num('crossThBheadOnly', np.sqrt(vB ** 2 * sim.SIG_GYRO ** 2 * sim.T * tauB ** 3 / 3), '%.1f')
num('psiZeroB', np.rad2deg(np.sqrt(P0psi)), '%.2f')
num('alongPredStdOdo', sim.SIG_V * np.sqrt(len(tt) - 1) * sim.T, '%.3f')

fig, ax = plt.subplots(figsize=(6.2, 3.6))
ax.scatter(crB, alB, s=7, color=C_EKF, alpha=0.6, label='EKF error, %d runs' % N_MC)
cc = np.linspace(crB.min() * 1.1, crB.max() * 1.1, 200)
ax.plot(cc, -cc ** 2 / (2 * dist_B), color=C_GPS, lw=1.5,
        label=r'bound: along $=-$cross$^2/(2d)$, $d=%.0f$ m' % dist_B)
ax.axhline(alB.mean(), color='k', ls='--', lw=0.9, label='MC mean along-track error (%.2f m)' % alB.mean())
ax.axhline(bias_theory, color=C_ENV, ls=':', lw=1.4, label='second-order prediction (%.2f m)' % bias_theory)
ax.set_xlabel('cross-track error [m]'); ax.set_ylabel('along-track error [m]')
ax.set_title('Position error at the exit of tunnel B (t = %.1f s)' % t[kB_exit])
ax.legend(loc='lower center', ncol=1, fontsize=7)
ax.set_ylim(alB.min() - 8, 12)
fig.savefig(f'{OUT_FIG}/fig_banana.png'); plt.close(fig)

# ================================================================ figures: scenario
# track map
fig, ax = plt.subplots(figsize=(6.4, 6.4))
ax.plot(sens['gps'][:, 0], sens['gps'][:, 1], '.', ms=1.5, color=C_GPS, alpha=0.35, label='GPS fixes (seed %d)' % SEED_REP)
ax.plot(truth['x'], truth['y'], color=C_TRUE, lw=1.2, label='reference (truth)')
for z in (sim.FOREST, sim.TUNNEL_A, sim.TUNNEL_B):
    m = zone == z
    ax.plot(truth['x'][m], truth['y'][m], color=ZONE_COL[z], lw=6, alpha=0.9, solid_capstyle='butt',
            label=sim.ZONE_NAMES[z], zorder=1)
ax.plot(truth['x'][0], truth['y'][0], 'k>', ms=9, label='start / finish')
for tt_ in range(20, int(t[-1]), 40):
    k = int(tt_ / sim.T)
    ax.annotate('', xy=(truth['x'][k + 3], truth['y'][k + 3]), xytext=(truth['x'][k], truth['y'][k]),
                arrowprops=dict(arrowstyle='->', color='k', lw=1.2))
    ax.text(truth['x'][k] + 25, truth['y'][k] + 10, '%d s' % tt_, fontsize=7)
ax.set_aspect('equal'); ax.set_xlabel('x [m]'); ax.set_ylabel('y [m]')
ax.legend(loc='center', bbox_to_anchor=(0.45, 0.32), fontsize=7)
ax.set_title('Simulated test track (%.0f m loop)' % tr['length'])
fig.savefig(f'{OUT_FIG}/fig_track.png'); plt.close(fig)

# GPS error of the representative run
gerr = np.hypot(sens['gps'][:, 0] - truth['x'], sens['gps'][:, 1] - truth['y'])
num('gpsForestFracTen', 100 * np.mean(gerr[zone == sim.FOREST] > 10), '%.0f')
num('gpsForestMean', np.nanmean(gerr[zone == sim.FOREST]))
num('gpsOpenMean', np.nanmean(gerr[zone == sim.OPEN]))

# ================================================================ figures: single run (paper style)
pred2 = 2 * np.sqrt(res['P'][:, 0, 0] + res['P'][:, 1, 1])
fig, ax = plt.subplots(figsize=(8, 3.0))
ax.semilogy(t, er['eucl'], color=C_EKF, lw=0.9, label='EKF Euclidean error')
ax.semilogy(t, pred2, color=C_ENV, lw=0.9, ls='--', label=r'$2\sqrt{P_{xx}+P_{yy}}$')
ax.semilogy(t, gerr, '.', ms=1.2, color=C_GPS, alpha=0.4, label='GPS error')
shade(ax, label=False); ax.set_xlabel('time [s]'); ax.set_ylabel('error [m]')
ax.set_ylim(0.03, 400); ax.legend(loc='upper left', ncol=3)
fig.savefig(f'{OUT_FIG}/fig_eucl.png'); plt.close(fig)

# NIS of the representative run (numbers only)
k_g = ~np.isnan(res['nis'])
W_MA = int(5.0 / sim.T)
nis_ma = np.full(K + 1, np.nan)
for k in range(K + 1):
    w_ = res['nis'][max(0, k - W_MA + 1):k + 1]
    w_ = w_[~np.isnan(w_)]
    if w_.size == W_MA:
        nis_ma[k] = w_.mean()
lo_ma, hi_ma = chi2.ppf([0.025, 0.975], 2 * W_MA) / W_MA
num('maLo', lo_ma); num('maHi', hi_ma); num('maW', W_MA, '%d')
mma = seg['open'] & ~np.isnan(nis_ma)
num('maFracIn', 100 * np.mean((nis_ma[mma] >= lo_ma) & (nis_ma[mma] <= hi_ma)), '%.0f')
num('nisFracAbove', 100 * np.mean(res['nis'][k_g & seg['open']] > chi2.ppf(0.95, 2)), '%.1f')
num('nisFracAboveForest', 100 * np.mean(res['nis'][k_g & seg['forest']] > chi2.ppf(0.95, 2)), '%.1f')

# ================================================================ figures: Monte Carlo
fig, ax = plt.subplots(2, 1, figsize=(8, 5.0), sharex=True)
ax[0].semilogy(t, rmse_t, color=C_EKF, label='MC RMS position error')
ax[0].semilogy(t, pred_t, color=C_ENV, ls='--', label=r'filter-predicted $\sqrt{\overline{P_{xx}+P_{yy}}}$')
ax[0].set_ylabel('[m]'); ax[0].legend(loc='upper left')
ax[1].semilogy(t, np.rad2deg(psi_rmse_t), color=C_EKF, label='MC RMS heading error')
ax[1].semilogy(t, np.rad2deg(psi_pred_t), color=C_ENV, ls='--', label=r'predicted $\sqrt{\overline{P_{\psi\psi}}}$')
ax[1].set_ylabel('[deg]'); ax[1].set_xlabel('time [s]'); ax[1].legend(loc='upper left')
for a in ax:
    shade(a, label=False)
fig.savefig(f'{OUT_FIG}/fig_mc_rmse.png'); plt.close(fig)

# ================================================================ sensitivity A: gyro noise
sensA = []
for sg in GYRO_LIST:
    Ms = mc(N_SENS, SEEDS, sig_gyro=sg)
    r_ = np.sqrt((Ms['eucl'] ** 2).mean(0))
    p_ = np.sqrt((Ms['P'][:, :, 0, 0] + Ms['P'][:, :, 1, 1]).mean(0))
    nees_ = Ms['nees'].mean(0)
    opn = seg_stats_mc(Ms, 'open')
    kA_in, kB_in = ZT[sim.TUNNEL_A][2] - 1, ZT[sim.TUNNEL_B][2] - 1
    sensA.append(dict(sg=sg, rA=r_[kA_exit], pA=p_[kA_exit], rB=r_[kB_exit], pB=p_[kB_exit],
                      nA_in=nees_[kA_in], nB_in=nees_[kB_in],
                      nA=nees_[kA_exit], nB=nees_[kB_exit], open=opn['rmse'], open_nees=opn['nees'],
                      aeeA=seg_stats_mc(Ms, 'tunA')['aee'], aeeB=seg_stats_mc(Ms, 'tunB')['aee']))
with open(f'{OUT_GEN}/table_gyro.tex', 'w') as f:
    f.write('\\begin{tabular}{@{}rrrrrrrrrrr@{}}\n\\toprule\n')
    f.write('& \\multicolumn{4}{c}{Tunnel A} & \\multicolumn{4}{c}{Tunnel B} & \\multicolumn{2}{c}{Open road}\\\\\n')
    f.write('\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\\cmidrule(l){10-11}\n')
    f.write('$\\sigma_{gyro}$ & exit RMS & exit pred. & NEES & NEES & exit RMS & exit pred. & NEES & NEES & RMSE & NEES\\\\\n')
    f.write('{[rad/s]} & {[m]} & {[m]} & entry & exit & {[m]} & {[m]} & entry & exit & {[m]} & \\\\\n\\midrule\n')
    for d in sensA:
        f.write('%.3f & %.2f & %.2f & %.2f & %.2f & %.2f & %.2f & %.2f & %.2f & %.2f & %.2f\\\\\n' % (
            d['sg'], d['rA'], d['pA'], d['nA_in'], d['nA'], d['rB'], d['pB'], d['nB_in'], d['nB'], d['open'], d['open_nees']))
    f.write('\\bottomrule\n\\end{tabular}\n')
for d, tag in zip(sensA, ['I', 'II', 'III', 'IV', 'V']):
    num('gNAin' + tag, d['nA_in']); num('gNA' + tag, d['nA'])
    num('gRA' + tag, d['rA']); num('gRB' + tag, d['rB']); num('gNB' + tag, d['nB']); num('gOpen' + tag, d['open'])

# ================================================================ sensitivity B: time-correlated GPS error
Mg = mc(N_SENS, SEEDS, gps_mode='gm')
MCG = {s_: seg_stats_mc(Mg, s_) for s_ in SEG_ORDER}
MCW = {s_: seg_stats_mc(M, s_) for s_ in SEG_ORDER}   # (300-run white reference)
with open(f'{OUT_GEN}/table_gm.tex', 'w') as f:
    f.write('\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\n')
    f.write('& \\multicolumn{3}{c}{White GPS error (main)} & \\multicolumn{3}{c}{Correlated GPS error}\\\\\n')
    f.write('\\cmidrule(lr){2-4}\\cmidrule(l){5-7}\n')
    f.write('Segment & Mean AEE [m] & $\\overline{\\mathrm{NEES}}$ & $\\overline{\\mathrm{NIS}}$ & Mean AEE [m] & $\\overline{\\mathrm{NEES}}$ & $\\overline{\\mathrm{NIS}}$\\\\\n\\midrule\n')
    for s_ in ['open', 'forest', 'tunA', 'tunB', 'all']:
        a_, b_ = MCW[s_], MCG[s_]
        fn = lambda v: '--' if np.isnan(v) else '%.2f' % v
        f.write('%s & %.2f & %.2f & %s & %.2f & %.2f & %s\\\\\n' % (
            SEG_LABEL[s_], a_['aee'], a_['nees'], fn(a_['nis']), b_['aee'], b_['nees'], fn(b_['nis'])))
    f.write('\\bottomrule\n\\end{tabular}\n')
num('gmAEEOpen', MCG['open']['aee']); num('gmNEESOpen', MCG['open']['nees']); num('gmNISOpen', MCG['open']['nis'])
num('gmAEEAll', MCG['all']['aee']); num('gmMaxAll', MCG['all']['max'])
num('gmPerAxis', np.sqrt(2.0 ** 2 + 1.0 ** 2))

# ================================================================ write macros
import re


def tex_value(v_):
    """Typeset a number for LaTeX: true minus sign, scientific notation as a x 10^b."""
    m = re.fullmatch(r'(-?)(\d+(?:\.\d+)?)e([+-])(\d+)', v_)
    if m:
        sign, mant, es, ex = m.groups()
        ex = int(ex)
        if ex == 0 and float(mant) == 0:
            return '0'
        return '\\ensuremath{%s%s\\times10^{%s%d}}' % ('-' if sign else '', mant, '-' if es == '-' else '', ex)
    if v_.startswith('-'):
        return '\\ensuremath{-}' + v_[1:]
    return v_


with open(f'{OUT_GEN}/numbers.tex', 'w') as f:
    for k_, v_ in sorted(NUM.items()):
        f.write('\\newcommand{\\%s}{%s}\n' % (k_, tex_value(v_)))
print('representative seed', SEED_REP)
for k_, v_ in sorted(NUM.items()):
    print(k_, v_)
