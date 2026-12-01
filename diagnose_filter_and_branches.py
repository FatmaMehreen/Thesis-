"""
Diagnostics used for the supervisor's filter / branching questions.

Run from the folder that contains rover_sim_baseline.py and rover_sim_v2.py:
    py -3.13 diagnose_filter_and_branches.py            (all three checks)
    py -3.13 diagnose_filter_and_branches.py coverage   (check 1 only)
    py -3.13 diagnose_filter_and_branches.py matched    (check 2 only)
    py -3.13 diagnose_filter_and_branches.py branches   (check 3 only)

It only imports your simulators; it does not edit them.
"""
import os
import sys

os.environ.setdefault("ROVER_CACHE", "cache")      # same variable the simulators use
which = sys.argv[1] if len(sys.argv) > 1 else "all"
sys.argv = [sys.argv[0]]                           # stop rover_sim_v2 from reading our argument

import numpy as np
import rover_sim_baseline as B
import rover_sim_v2 as V

CHI2_95_2DOF = 5.991


def run_fault_free(cfg, seeds, method="consec", collect=None):
    """Step the simulator for each seed; call collect(sim, k) at 10 Hz after the start-up period."""
    F = B.FAULTS["C0_fault_free"]
    for seed in seeds:
        s = V.Sim(seed, F, method, cfg)
        while True:
            k = s.k
            more = s.step()
            if collect is not None and s.ekf is not None and k % 10 == 0 and k > 200:
                collect(s, k)
            if not more:
                break


# ---------------------------------------------------------------------------
# Check 1: why does the filter's 95 % ellipse hold the truth only ~19 % of the time?
# ---------------------------------------------------------------------------
def check_coverage():
    rows = []

    def collect(s, k):
        P = s.ekf.P[:2, :2]
        e = s.ekf.x[:2] - s.p                       # estimate - truth (truth used for evaluation only)
        d2 = e @ np.linalg.solve(P, e)
        d2_plus = e @ np.linalg.solve(P + np.eye(2) * 0.3 ** 2, e)   # add the unmodelled GM variance
        g = s.gm[k // 10]                           # simulated Gauss-Markov GNSS error at this epoch
        rows.append((d2, d2_plus, e @ g, g @ g, e @ e, np.sqrt(0.5 * (P[0, 0] + P[1, 1]))))

    run_fault_free(B.CFG, range(20), collect=collect)
    r = np.array(rows)
    print("CHECK 1: fault-free coverage, seeds 0-19, rule R2")
    print(f"  samples                                   : {len(r)}")
    print(f"  coverage of filter's own 95% ellipse      : {np.mean(r[:, 0] <= CHI2_95_2DOF):.3f}")
    print(f"  mean NEES (ideal = 2)                     : {r[:, 0].mean():.1f}")
    print(f"  coverage with 0.3^2 m^2 added to P        : {np.mean(r[:, 1] <= CHI2_95_2DOF):.3f}")
    print(f"  rms position error [m]                    : {np.sqrt(r[:, 4].mean()):.3f}")
    print(f"  mean filter sigma_pos [m]                 : {r[:, 5].mean():.3f}")
    print(f"  rms of simulated GM GNSS error (2D) [m]   : {np.sqrt(r[:, 3].mean()):.3f}")
    print(f"  regression of error on GM error           : {r[:, 2].sum() / r[:, 3].sum():.2f}")


# ---------------------------------------------------------------------------
# Check 2: are the covariance equations right? Remove the correlated GNSS error
# and match the filter's GNSS sigma to the simulation; coverage should be ~95 %.
# ---------------------------------------------------------------------------
def coverage_for(cfg, seeds):
    vals = []

    def collect(s, k):
        P = s.ekf.P[:2, :2]
        e = s.ekf.x[:2] - s.p
        vals.append(e @ np.linalg.solve(P, e))

    run_fault_free(cfg, seeds, collect=collect)
    v = np.array(vals)
    return np.mean(v <= CHI2_95_2DOF), v.mean()


def check_matched():
    print("CHECK 2: covariance consistency, seeds 0-9")
    c = dict(B.CFG)
    c["gnss_gm"] = 1e-6                                   # (almost) no correlated GNSS error
    cov, nees = coverage_for(c, range(10))
    print(f"  no GM error, filter sigma 0.6 vs true white 0.5 : coverage {cov:.3f}, mean NEES {nees:.2f}")
    c["gnss_white"] = 0.6                                 # true white noise matches the filter's assumption
    cov, nees = coverage_for(c, range(10))
    print(f"  no GM error, white noise matched (0.6)           : coverage {cov:.3f}, mean NEES {nees:.2f}")


# ---------------------------------------------------------------------------
# Check 3: branches share noise realisations but generate measurements from their
# OWN trajectory. From one saved state, compare HOLD and RESUME.
# ---------------------------------------------------------------------------
def check_branches(seed=0, loc="straight"):
    F = V.make_faults(loc, "lasting", "none", V.SCEN_T0[loc])
    snap = V.prefix_to_decision(seed, F, V.SCEN_T0[loc] + 12)
    out = {}
    for pol in ("HOLD", "SLOW", "RESUME"):
        b = snap.clone()
        b.arm(pol, 10.0)
        rec = []
        for _ in range(1500):
            k = b.k
            b.step()
            if (k % 10 == 0 and b.trust is not None and len(b.trust.fixes) > 0
                    and abs(b.trust.fixes[-1][0] - k * 0.01) < 1e-6):
                rec.append((b.p.copy(), np.array(b.trust.fixes[-1][1:]) - b.p))
        out[pol] = rec
    n = min(len(v) for v in out.values())
    d_noise = max(np.abs(out["HOLD"][i][1] - out["RESUME"][i][1]).max() for i in range(n))
    d_pos = max(np.linalg.norm(out["HOLD"][i][0] - out["RESUME"][i][0]) for i in range(n))
    print("CHECK 3: HOLD vs RESUME from one saved state")
    print(f"  GNSS epochs compared                              : {n}")
    print(f"  max difference in (fix - true position) [m]       : {d_noise:.2e}   (same noise realisation)")
    print(f"  max difference in true position [m]               : {d_pos:.2f}     (own trajectory)")


if __name__ == "__main__":
    if which in ("all", "coverage"):
        check_coverage()
        print()
    if which in ("all", "matched"):
        check_matched()
        print()
    if which in ("all", "branches"):
        check_branches()
