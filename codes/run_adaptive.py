"""run_adaptive.py - experiments for the adaptive-R extension.

What it does
  1. Compares four ways of setting the GPS noise R over 300 runs:
     fixed (paper), covariance matching, NIS matching, and oracle.
  2. Checks the results against the theory in the report.
  3. Ablation: what the gate and the hold after tunnels each contribute.
  4. Effect of the window length (10, 25, 50, 100 fixes).
  5. Behaviour when the GPS error varies slowly over time.

Outputs
  figures/fig_ad_sigma.png         estimated GPS noise level (used in report.pdf)
  generated/table_ad_*.tex         result tables (LaTeX)
  generated/adaptive_numbers.tex   numbers quoted in the report, as LaTeX macros

Run after run_all.py:  python codes/run_adaptive.py   (about ten minutes)
Outputs go to the project folder, one level above codes/.
"""
import os
import re
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import chi2
import sim
import adaptive as ad

# outputs go to figures/ and generated/ in the project folder (one level above codes/)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_FIG, OUT_GEN = os.path.join(ROOT, 'figures'), os.path.join(ROOT, 'generated')
N_MC = 300                       # main comparison (same as run_all.py)
N_SENS = 200                     # ablations and sensitivity
SEEDS = [1000 + i for i in range(N_MC)]
SEED_REP = 1293                  # representative run of run_all.py
REC = 10.0

plt.rcParams.update({'font.size': 9, 'axes.grid': True, 'grid.alpha': 0.3,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'savefig.dpi': 200, 'savefig.bbox': 'tight', 'legend.fontsize': 8,
                     'path.simplify': False})
ZONE_COL = {sim.FOREST: '#8fbf7f', sim.TUNNEL_A: '#9e9e9e', sim.TUNNEL_B: '#5f5f5f'}
C = {'fixed': '#d95f02', 'cm': '#7570b3', 'nis': '#1f5fbf', 'oracle': '#222222'}
LBL = {'fixed': 'fixed $R$ (paper)', 'cm': 'covariance matching', 'nis': 'NIS matching',
       'oracle': 'oracle $R$'}
NUM = {}


def num(name, value, fmt='%.2f'):
    assert re.fullmatch(r'[A-Za-z]+', name), name
    NUM[name] = fmt % value if not isinstance(value, str) else value


# ================================================================ truth, segments
truth = sim.make_truth()
t, K, zone = truth['t'], truth['K'], truth['zone']


def zt(z):
    ks = np.where(zone == z)[0]
    return t[ks[0]], t[ks[-1]], ks[0], ks[-1]


ZT = {z: zt(z) for z in (sim.FOREST, sim.TUNNEL_A, sim.TUNNEL_B)}
seg = {'open': zone == sim.OPEN}
for name, z in (('recF', sim.FOREST), ('recA', sim.TUNNEL_A), ('recB', sim.TUNNEL_B)):
    m = (t > ZT[z][1]) & (t <= ZT[z][1] + REC)
    seg[name] = m
    seg['open'] &= ~m
seg['forest'] = zone == sim.FOREST
seg['all'] = np.ones(K + 1, bool)
seg['pre'] = t < ZT[sim.FOREST][0]
seg['postB'] = (t > ZT[sim.TUNNEL_B][1] + REC) & (t <= ZT[sim.TUNNEL_B][1] + 60)
kB = ZT[sim.TUNNEL_B][3]
kF0, kF1 = ZT[sim.FOREST][2], ZT[sim.FOREST][3]


def shade(ax):
    for z, (a, b, _, _) in ZT.items():
        ax.axvspan(a, b, color=ZONE_COL[z], alpha=0.35, lw=0)


def mc(method, n_runs, gps_mode='white', **kw):
    keys = ['eucl', 'ex', 'ey', 'nees', 'nis', 'r', 'Pxx', 'Pyy', 'M', 'nu', 'used']
    out = {k: [] for k in keys}
    iters = []
    for sd in SEEDS[:n_runs]:
        rng = np.random.default_rng(sd)
        sens = sim.make_sensors(truth, rng, gps_mode=gps_mode)
        res = ad.run(truth, sens, rng, method, **kw)
        er = sim.errors(truth, res)
        out['eucl'].append(er['eucl']); out['ex'].append(er['ex']); out['ey'].append(er['ey'])
        out['nees'].append(er['nees']); out['nis'].append(res['nis']); out['r'].append(res['r'])
        out['Pxx'].append(res['P'][:, 0, 0]); out['Pyy'].append(res['P'][:, 1, 1])
        out['M'].append(res['M']); out['nu'].append(res['nu']); out['used'].append(res['used'])
        iters.append(res['iters'])
    out = {k: np.array(v) for k, v in out.items()}
    out['iters'] = np.concatenate(iters) if iters else np.array([])
    return out


def rms(M, m):
    return np.sqrt(np.mean(M['eucl'][:, m] ** 2))


def nmean(a):
    return np.nanmean(a) if np.any(~np.isnan(a)) else np.nan


def in2s(M, m):
    inx = np.abs(M['ex'][:, m]) <= 2 * np.sqrt(M['Pxx'][:, m])
    iny = np.abs(M['ey'][:, m]) <= 2 * np.sqrt(M['Pyy'][:, m])
    return 100 * 0.5 * (inx.mean() + iny.mean())


t0 = time.time()
# ================================================================ 1. main comparison
METHODS = ['fixed', 'cm', 'nis', 'oracle']
MC = {m: mc(m, N_MC) for m in METHODS}
print('main MC done', time.time() - t0)

# check: 'fixed' must reproduce the main experiment of run_all.py
rng = np.random.default_rng(SEED_REP); sens = sim.make_sensors(truth, rng)
a_ = sim.run_ekf(truth, sens, rng)
rng = np.random.default_rng(SEED_REP); sens = sim.make_sensors(truth, rng)
b_ = ad.run(truth, sens, rng, 'fixed')
num('adReproDiff', max(np.abs(a_['X'] - b_['X']).max(), np.abs(a_['P'] - b_['P']).max()), '%.1e')

# representative run, all methods
REP = {}
for m in METHODS:
    rng = np.random.default_rng(SEED_REP); sens = sim.make_sensors(truth, rng)
    res = ad.run(truth, sens, rng, m)
    res['err'] = sim.errors(truth, res)
    REP[m] = res
rep_gps = sens['gps']

# ---- main table
SEGT = [('open', 'Open road'), ('forest', 'Forest'), ('recF', 'Recovery after forest'),
        ('exitB', 'Exit of tunnel B'), ('recB', 'Recovery after tunnel B'), ('all', 'Whole track')]
lines = [r'\begin{tabular}{@{}l' + 'rrr' * 4 + '@{}}', r'\toprule',
         ' & ' + ' & '.join(r'\multicolumn{3}{c}{%s}' % s for s in
                            ['Fixed $\\mR$ (paper)', 'Covariance matching', 'NIS matching', 'Oracle $\\mR$']) + r'\\',
         ''.join(r'\cmidrule(lr){%d-%d}' % (2 + 3 * i, 4 + 3 * i) for i in range(4)),
         'Segment' + ' & RMSE & NEES & NIS' * 4 + r'\\', r' & [m] & & ' * 1 + r'& [m] & & ' * 3 + r'\\',
         r'\midrule']
lines[5] = ' & [m] & &' + ' & [m] & &' * 3 + r'\\'
for s_, lab in SEGT:
    row = lab
    for m in METHODS:
        if s_ == 'exitB':
            msk = np.zeros(K + 1, bool); msk[kB] = True
        else:
            msk = seg[s_]
        nis_ = nmean(MC[m]['nis'][:, msk])
        row += ' & %.2f & %.2f & %s' % (rms(MC[m], msk), MC[m]['nees'][:, msk].mean(),
                                        '--' if np.isnan(nis_) else '%.2f' % nis_)
    lines.append(row + r'\\')
lines += [r'\bottomrule', r'\end{tabular}']
open(f'{OUT_GEN}/table_ad_main.tex', 'w').write('\n'.join(lines) + '\n')

# ---- forest table (paper-style criteria)
f = seg['forest']
rows = [('Mean AEE [m]', lambda M: M['eucl'][:, f].mean()),
        ('Mean maximum error [m]', lambda M: M['eucl'][:, f].max(axis=1).mean()),
        (r'Errors inside $\pm2\sigma$ [\%]', lambda M: in2s(M, f)),
        (r'NIS above $\chi^2_{2;0.95}=5.99$ [\%]', lambda M: 100 * np.nanmean(M['nis'][:, f] > chi2.ppf(0.95, 2))),
        (r'Mean $\hat\sigma_G=\sqrt{r}$ used by the filter [m]', lambda M: np.nanmean(np.sqrt(M['r'][:, f])))]
lines = [r'\begin{tabular}{@{}lrrrr@{}}', r'\toprule',
         r'Forest & Fixed $\mR$ & Cov.\ matching & NIS matching & Oracle $\mR$\\', r'\midrule']
for lab, fn in rows:
    lines.append(lab + ''.join(' & %.2f' % fn(MC[m]) for m in METHODS) + r'\\')
lines += [r'\bottomrule', r'\end{tabular}']
open(f'{OUT_GEN}/table_ad_forest.tex', 'w').write('\n'.join(lines) + '\n')

for m, tag in (('fixed', 'Fix'), ('cm', 'Cm'), ('nis', 'Nis'), ('oracle', 'Or')):
    num('adRmsForest' + tag, rms(MC[m], f)); num('adNeesForest' + tag, MC[m]['nees'][:, f].mean())
    num('adNisForest' + tag, nmean(MC[m]['nis'][:, f]))
    num('adNisHiForest' + tag, 100 * np.nanmean(MC[m]['nis'][:, f] > chi2.ppf(0.95, 2)), '%.1f')
    num('adInForest' + tag, in2s(MC[m], f), '%.1f')
    num('adAeeForest' + tag, MC[m]['eucl'][:, f].mean())
    num('adRmsOpen' + tag, rms(MC[m], seg['open'])); num('adNeesOpen' + tag, MC[m]['nees'][:, seg['open']].mean())
    num('adNisOpen' + tag, nmean(MC[m]['nis'][:, seg['open']]))
    num('adRmsRecF' + tag, rms(MC[m], seg['recF'])); num('adNeesRecF' + tag, MC[m]['nees'][:, seg['recF']].mean())
    num('adNisRecF' + tag, nmean(MC[m]['nis'][:, seg['recF']]))
    num('adRmsRecB' + tag, rms(MC[m], seg['recB'])); num('adNeesRecB' + tag, MC[m]['nees'][:, seg['recB']].mean())
    num('adNeesAll' + tag, MC[m]['nees'].mean()); num('adNisAll' + tag, nmean(MC[m]['nis']))
    num('adRmsExitB' + tag, rms(MC[m], np.arange(K + 1) == kB)); num('adNeesExitB' + tag, MC[m]['nees'][:, kB].mean())

# ---- theory checks
# (a) expected NIS of the fixed filter in the forest: E[eps] = tr(S^-1 (M + r* I))
Mf = MC['fixed']['M'][:, f]                       # (runs, nf, 2, 2)
S = Mf + ad.R0 * np.eye(2)
C_ = Mf + sim.SIG_GPS_FOREST ** 2 * np.eye(2)
num('adNisPredFix', np.mean(np.trace(np.linalg.solve(S, C_), axis1=-2, axis2=-1)))
num('adMForestFix', np.mean(np.trace(Mf, axis1=-2, axis2=-1)) / 2)
num('adMForestNis', np.mean(np.trace(MC['nis']['M'][:, f], axis1=-2, axis2=-1)) / 2)
num('adMOpenFix', np.mean(np.trace(MC['fixed']['M'][:, seg['pre'] & (t > 10)], axis1=-2, axis2=-1)) / 2)
num('adNisRatio', 2 * sim.SIG_GPS_FOREST ** 2 / ad.R0)
# (b) spread of the estimate in the forest, after the window has filled
mid = f & (t > ZT[sim.FOREST][0] + 10)
sig_hat = np.sqrt(MC['nis']['r'][:, mid])
num('adSigMeanForest', sig_hat.mean()); num('adSigStdForest', sig_hat.std(axis=0).mean())
num('adSigStdTheory', sim.SIG_GPS_FOREST / (2 * np.sqrt(ad.N_WIN)))
num('adSigRelStd', 100 * sig_hat.std(axis=0).mean() / sim.SIG_GPS_FOREST, '%.1f')
num('adSigRelTheory', 100 / (2 * np.sqrt(ad.N_WIN)), '%.0f')
# (c) floor on open road before the forest
pre = seg['pre'] & (t > 6)
num('adFloorFrac', 100 * np.mean(MC['nis']['r'][:, pre] <= ad.R0 * (1 + 1e-12)), '%.1f')
num('adFloorTheory', 100 * chi2.cdf(2 * ad.N_WIN, 2 * ad.N_WIN), '%.1f')
num('adSigOpen', np.nanmean(np.sqrt(MC['nis']['r'][:, pre])))
num('adSigOpenCm', np.nanmean(np.sqrt(MC['cm']['r'][:, pre])))
num('adSigForestCm', np.nanmean(np.sqrt(MC['cm']['r'][:, mid])))
num('adItMean', MC['nis']['iters'].mean(), '%.1f'); num('adItMax', MC['nis']['iters'].max(), '%d')
num('adNWin', ad.N_WIN, '%d'); num('adNMin', ad.N_MIN, '%d'); num('adHold', ad.HOLD, '%.0f')
num('adWinSec', ad.N_WIN * sim.T, '%.0f')
num('adNMC', N_MC, '%d'); num('adNSens', N_SENS, '%d')
num('adChiLo', chi2.ppf(0.025, 2 * ad.N_WIN) / ad.N_WIN); num('adChiHi', chi2.ppf(0.975, 2 * ad.N_WIN) / ad.N_WIN)
# response time of the MC-mean estimate at the forest entry / exit (10 % -> 90 %)
sm = np.sqrt(np.nanmean(MC['nis']['r'], axis=0))


def rise_time(s_mean, lo, hi, k0, up=True):
    a = lo + 0.1 * (hi - lo); b = lo + 0.9 * (hi - lo)
    seq = s_mean[k0:]
    if up:
        ka = np.argmax(seq >= a); kb_ = np.argmax(seq >= b)
    else:
        ka = np.argmax(seq <= b); kb_ = np.argmax(seq <= a)
    return (kb_ - ka) * sim.T, kb_ * sim.T


num('adRise', rise_time(sm, ad.R0 ** 0.5, sim.SIG_GPS_FOREST, kF0)[1], '%.1f')
num('adFall', rise_time(sm, ad.R0 ** 0.5, sim.SIG_GPS_FOREST, kF1 + 1, up=False)[1], '%.1f')
num('adRiseCm', rise_time(np.sqrt(np.nanmean(MC['cm']['r'], axis=0)), ad.R0 ** 0.5, sim.SIG_GPS_FOREST, kF0)[1], '%.1f')
# representative run numbers
for m, tag in (('fixed', 'Fix'), ('nis', 'Nis')):
    e = REP[m]['err']
    num('adRepAeeForest' + tag, e['eucl'][f].mean()); num('adRepMaxForest' + tag, e['eucl'][f].max())
    num('adRepNisForest' + tag, np.nanmean(REP[m]['nis'][f]))
num('adRepSigMax', np.nanmax(np.sqrt(REP['nis']['r'][f])))
print('theory done', time.time() - t0)

# ================================================================ 2. ablation: gate and hold
ABL = [('no gate, no hold', dict(gate=False, hold=0.0)),
       ('gate, no hold', dict(gate=True, hold=0.0)),
       ('gate, hold 15 s', dict(gate=True, hold=15.0)),
       ('gate, hold 30 s', dict(gate=True, hold=30.0)),
       ('gate, hold 60 s (chosen)', dict(gate=True, hold=60.0)),
       ('gate, hold 90 s', dict(gate=True, hold=90.0))]
ABL_RES = {}
ABL_RES['fixed'] = mc('fixed', N_SENS)
for lab, kw in ABL:
    ABL_RES[lab] = mc('nis', N_SENS, **kw)
lines = [r'\begin{tabular}{@{}lrrrrrr@{}}', r'\toprule',
         r' & \multicolumn{2}{c}{Forest} & \multicolumn{2}{c}{0--10\,s after tunnel B} & '
         r'\multicolumn{2}{c}{10--60\,s after tunnel B}\\',
         r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}',
         r'Variant & RMSE [m] & NEES & RMSE [m] & $\hat\sigma_G$ [m] & RMSE [m] & $\hat\sigma_G$ [m]\\', r'\midrule']
for lab in ['fixed'] + [a for a, _ in ABL]:
    M = ABL_RES[lab]
    name = r'Fixed $\mR$ (reference)' if lab == 'fixed' else 'NIS matching: ' + lab
    lines.append(name + ' & %.2f & %.2f & %.2f & %.2f & %.2f & %.2f' % (
        rms(M, f), M['nees'][:, f].mean(), rms(M, seg['recB']),
        np.nanmean(np.sqrt(M['r'][:, seg['recB']])), rms(M, seg['postB']),
        np.nanmean(np.sqrt(M['r'][:, seg['postB']]))) + r'\\')
lines += [r'\bottomrule', r'\end{tabular}']
open(f'{OUT_GEN}/table_ad_ablation.tex', 'w').write('\n'.join(lines) + '\n')
for lab, tag in (('fixed', 'Fix'), ('no gate, no hold', 'NoGate'), ('gate, no hold', 'NoHold'),
                 ('gate, hold 60 s (chosen)', 'Hold')):
    M = ABL_RES[lab]
    num('adAbRecB' + tag, rms(M, seg['recB'])); num('adAbPostB' + tag, rms(M, seg['postB']))
    num('adAbSigRecB' + tag, np.nanmean(np.sqrt(M['r'][:, seg['recB']])))
    num('adAbSigPostB' + tag, np.nanmean(np.sqrt(M['r'][:, seg['postB']])))
    num('adAbNeesRecB' + tag, M['nees'][:, seg['recB']].mean())
# NEES of the fixed filter just after tunnel B (what the gate/hold protect against)
num('adNeesAfterBFix', ABL_RES['fixed']['nees'][:, seg['recB']].mean())
print('ablation done', time.time() - t0)

# ================================================================ 3. window length
WINS = [10, 25, 50, 100]
WIN_RES = {n: (ABL_RES['gate, hold 60 s (chosen)'] if n == ad.N_WIN else mc('nis', N_SENS, n_win=n))
           for n in WINS}
lines = [r'\begin{tabular}{@{}rrrrrrrr@{}}', r'\toprule',
         r'$N$ & Window & RMSE forest & NEES forest & NIS forest & Std of $\hat\sigma_G$ & '
         r'Rise time & RMSE after forest\\',
         r' & [s] & [m] & & & [m] & [s] & [m]\\', r'\midrule']
for n in WINS:
    M = WIN_RES[n]
    s_ = np.sqrt(np.nanmean(M['r'], axis=0))
    lines.append('%d & %.0f & %.2f & %.2f & %.2f & %.2f & %.1f & %.2f' % (
        n, n * sim.T, rms(M, f), M['nees'][:, f].mean(), nmean(M['nis'][:, f]),
        np.sqrt(M['r'][:, mid]).std(axis=0).mean(),
        rise_time(s_, ad.R0 ** 0.5, sim.SIG_GPS_FOREST, kF0)[1], rms(M, seg['recF'])) + r'\\')
lines += [r'\bottomrule', r'\end{tabular}']
open(f'{OUT_GEN}/table_ad_window.tex', 'w').write('\n'.join(lines) + '\n')
print('window done', time.time() - t0)

# ================================================================ 4. time-correlated GPS
GM = {m: mc(m, N_SENS, gps_mode='gm') for m in ('fixed', 'nis')}
for m, tag in (('fixed', 'Fix'), ('nis', 'Nis')):
    M = GM[m]
    num('adGmAeeOpen' + tag, M['eucl'][:, seg['open']].mean())
    num('adGmNisOpen' + tag, nmean(M['nis'][:, seg['open']]))
    num('adGmNeesOpen' + tag, M['nees'][:, seg['open']].mean())
    num('adGmAeeForest' + tag, M['eucl'][:, f].mean())
    num('adGmNeesForest' + tag, M['nees'][:, f].mean())
    num('adGmNisForest' + tag, nmean(M['nis'][:, f]))
num('adGmSigOpen', np.nanmean(np.sqrt(GM['nis']['r'][:, seg['open']])))
num('adGmSigForest', np.nanmean(np.sqrt(GM['nis']['r'][:, mid])))
num('adGmFloorOpen', 100 * np.mean(GM['nis']['r'][:, seg['open'] & ~np.isnan(GM['nis']['r'][0])] <= ad.R0 * (1 + 1e-12)), '%.0f')
print('gm done', time.time() - t0)

# ================================================================ figure: the estimated GPS sigma
fig, ax = plt.subplots(figsize=(7.2, 3.0))
shade(ax)
tsig = np.where(zone == sim.FOREST, sim.SIG_GPS_FOREST, sim.SIG_GPS_OPEN).astype(float)
tsig[(zone == sim.TUNNEL_A) | (zone == sim.TUNNEL_B)] = np.nan
ax.plot(t, tsig, color='k', lw=1.4, label=r'true $\sigma_G$')
ax.plot(t, np.where(np.isnan(tsig), np.nan, ad.R0 ** 0.5), color=C['fixed'], ls='--', lw=1.1, label=LBL['fixed'])
ax.plot(t, np.sqrt(REP['nis']['r']), color=C['nis'], lw=0.7, alpha=0.55, label='NIS matching, representative run')
ax.plot(t, np.sqrt(np.nanmean(MC['cm']['r'], axis=0)), color=C['cm'], lw=1.2, ls=':', label='covariance matching, mean of %d runs' % N_MC)
ax.plot(t, np.sqrt(np.nanmean(MC['nis']['r'], axis=0)), color=C['nis'], lw=1.6, label='NIS matching, mean of %d runs' % N_MC)
ax.set_xlim(t[0], t[-1]); ax.set_ylim(0, 11.5)
ax.set_xlabel('time [s]'); ax.set_ylabel(r'GPS std. per axis $\sqrt{r_k}$ [m]')
ax.legend(loc='upper right', ncol=2, fontsize=7)
fig.savefig(f'{OUT_FIG}/fig_ad_sigma.png'); plt.close(fig)

# Newton example: one forest window of the representative run (numbers only)
kk = np.where(seg['forest'] & (t >= 75.0))[0][0]
idx = np.where(REP['nis']['used'][:kk])[0][-ad.N_WIN:]
nus, Ms = REP['nis']['nu'][idx], REP['nis']['M'][idx]
lam, U = np.linalg.eigh(Ms); c2 = np.einsum('nij,ni->nj', U, nus) ** 2
gfun = lambda r_: np.mean(np.sum(c2 / (lam + r_), axis=1))
r_star, n_it = ad.nis_match(nus, Ms)
num('adExT', t[kk], '%.1f'); num('adExRoot', r_star, '%.1f'); num('adExSig', np.sqrt(r_star))
num('adExGzero', gfun(ad.R0)); num('adExIt', n_it, '%d')
num('adExCm', ad.cov_match(nus, Ms), '%.1f')
num('adExM', np.mean(np.trace(Ms, axis1=1, axis2=2)) / 2, '%.2f')

# ================================================================ write macros


def tex_value(v_):
    m = re.fullmatch(r'(-?)(\d+(?:\.\d+)?)e([+-])(\d+)', v_)
    if m:
        sign, mant, es, ex = m.groups()
        if int(ex) == 0 and float(mant) == 0:
            return '0'
        return '\\ensuremath{%s%s\\times10^{%s%d}}' % ('-' if sign else '', mant, '-' if es == '-' else '', int(ex))
    if v_.startswith('-'):
        return '\\ensuremath{-}' + v_[1:]
    return v_


with open(f'{OUT_GEN}/adaptive_numbers.tex', 'w') as fh:
    for k_, v_ in sorted(NUM.items()):
        fh.write('\\newcommand{\\%s}{%s}\n' % (k_, tex_value(v_)))
for k_, v_ in sorted(NUM.items()):
    print(k_, v_)
print('total time', time.time() - t0)
