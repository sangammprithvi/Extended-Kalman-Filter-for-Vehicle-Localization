# Extended Kalman Filter for Vehicle Localization

A simulation study of how an **extended Kalman filter (EKF)** keeps track of a car's position when GPS
gets bad or disappears completely.

The filter is a re-implementation of the EKF in A. Ndjeng Ndjeng, A. Lambert, D. Gruyer and S. Glaser,
*"Experimental comparison of Kalman filters for vehicle localization"*, IEEE Intelligent Vehicles
Symposium, 2009. It fuses three motion sensors (odometer, steering angle, gyrometer) with a low-cost GPS.
The original paper never tested a complete GPS outage. This project does: the car drives a simulated
test track that has a forest with poor GPS and two tunnels with no GPS at all.

Course project for **EE779 Advanced Signal Processing**, by Aman Russell and Prithvi Sangam.
The full write-up is in **[report.pdf](report.pdf)** (7 pages).

## The test track

![Simulated test track](figures/fig_track.png)

| Zone | Length | Duration | GPS noise per axis |
|---|---|---|---|
| Open road | about 2.8 km | | 2.5 m |
| Forest | 630 m | 43.6 s | 7 m (the filter still assumes 2.5 m) |
| Tunnel A (curved) | 314 m | 18.6 s | no GPS |
| Tunnel B (straight) | 900 m | 53.4 s | no GPS |

The loop is 4629 m long. Every result below is averaged over 300 Monte Carlo runs, each with new
sensor noise.

## Main results

**With GPS, the EKF is accurate and well calibrated.** On open road the RMS position error is
1.04 m, and the filter's own uncertainty estimate matches its real error (average NEES 3.04 and NIS
2.00, against expected values of 3 and 2).

**Without GPS, the error grows fast, and the filter predicts its size correctly.** At the tunnel exits
the RMS error is 20.82 m (tunnel A) and 93.95 m (tunnel B); the filter predicts 20.70 m and 91.78 m.
The growth is driven by gyrometer noise: a small heading error makes the car drift sideways faster and
faster.

![Position error over one lap](figures/fig_eucl.png)

**But after a long outage the filter is overconfident about the error's shape.** In tunnel B the true
errors lie on an *arc*, because the odometer measures the distance travelled very precisely while the
heading is uncertain. The EKF linearises the motion and so assumes a straight, thin *ellipse*. The
estimate also falls behind the car by 7.00 m on average (a second-order calculation predicts 6.66 m).
As a result the NEES at the tunnel exit is 35.39 instead of about 3, even though the heading itself
stays consistent (heading NEES 0.97, expected 1). This is exactly the weakness of the EKF that the
original paper pointed to.

![Errors at the exit of tunnel B lie on an arc](figures/fig_banana.png)

**Extension: estimating the GPS noise online.** Under trees the real GPS noise is 7 m, but the paper's
filter always assumes 2.5 m. We estimate the noise level at every GPS fix by matching the normalised
innovation squared (NIS) to its expected value over the last 5 s, solved with Newton's method.

| Forest, 300 runs | Fixed noise (paper) | Adaptive (NIS matching) | Oracle (true noise known) |
|---|---|---|---|
| RMS error | 2.47 m | 2.19 m | 2.13 m |
| NEES (expected 3) | 15.22 | 3.61 | 3.06 |
| NIS (expected 2) | 15.39 | 2.43 | 2.00 |

![Estimated GPS noise level](figures/fig_ad_sigma.png)

The adaptive filter is almost as good as the oracle. It cannot help inside tunnels, where there is no
GPS to learn from.

## Repository layout

```
codes/
  track.py          builds the test track and the speed profile
  sim.py            ground truth, sensor models, the EKF, and error measures
  adaptive.py       EKF that estimates the GPS noise level while it runs
  run_all.py        main experiments: 300 Monte Carlo runs, tunnel analysis, sensitivity studies
  run_adaptive.py   adaptive-noise experiments (run after run_all.py)
figures/            the figures used in the report
report.pdf          the project report
```

## How to run

Requirements: Python 3 with `numpy` (2.0 or newer), `scipy` and `matplotlib`.

```bash
pip install "numpy>=2" scipy matplotlib
python codes/run_all.py        # about 2.5 minutes
python codes/run_adaptive.py   # about 8 minutes, needs run_all.py first
```

The scripts write the figures to `figures/` and every number quoted in the report to `generated/`
(as LaTeX macros), regardless of the folder you start them from. All runs use fixed random seeds
(1000 to 1299), so the results are reproducible exactly.

## Reference

A. Ndjeng Ndjeng, A. Lambert, D. Gruyer and S. Glaser, "Experimental comparison of Kalman filters for
vehicle localization," in *Proc. IEEE Intelligent Vehicles Symposium*, 2009, pp. 441–446.
