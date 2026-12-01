#!/usr/bin/env python3
"""
FROZEN BASELINE (saved unchanged before the v2 work). Do not edit. rover_sim_v2.py imports this file.

rover_sim.py - 2D rover simulation for the recovery-rule study
==============================================================
Everything the supervisor asked for (steps 2-5) lives in this one file.

    python rover_sim.py faultfree     # step 2: fault-free run + route/corridor plot
    python rover_sim.py calibrate     # fault-free statistics used to set thresholds
    python rover_sim.py all           # steps 3-5: 4 faults x 3 rules x 20 seeds, tables, plots

Outputs go to ./plots and ./results next to this file.

Rules of the game (so nothing is "cheating"):
  * TRUE state (p, theta, v) only generates sensor data and is used for evaluation metrics.
  * The controller, the supervisor and every recovery rule see ONLY the estimate
    (EKF state/covariance) and measurements.
  * The reset after readmission uses buffered GNSS fixes (measurements), never true position.
  * The same noise draws are used for every method (paired comparison); the random
    stream depends only on the seed, not on the condition or the method.
"""
import math, json, csv, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PLOTS = os.path.join(HERE, "plots")
RES = os.path.join(HERE, "results")
os.makedirs(PLOTS, exist_ok=True)
os.makedirs(RES, exist_ok=True)

# =====================================================================
# 1. CONFIGURATION  (every number the supervisor wants documented)
# =====================================================================
CFG = dict(
    # ---- timing / sensor rates -------------------------------------
    dt=0.01,              # base simulation step [s]  -> IMU 100 Hz
    wheel_every=5,        # wheel encoders every 5 steps -> 20 Hz  (M3DGR /odom is 20 Hz)
    gnss_every=10,        # GNSS every 10 steps          -> 10 Hz  (M3DGR receiver_lla is 10 Hz)
    t_init=1.0,           # rover stands still for 1 s; filter initialised from these 10 GNSS fixes
    t_max=400.0,          # time-out [s]
    # ---- rover -----------------------------------------------------
    length=0.60, width=0.45,           # body size [m]
    v_cruise=1.0, v_turn=0.5, v_slow=0.4,   # speeds [m/s]
    a_acc=0.5, a_dec=1.0,              # acceleration / braking limits [m/s^2]
    w_max=0.8, k_head=1.5,             # yaw-rate limit [rad/s], heading gain [1/s]
    lookahead=1.5,                     # pure-pursuit look-ahead [m]
    turn_before=3.0, turn_after=1.5,   # slow to v_turn from 3 m before to 1.5 m after a corner
    corridor_half_width=2.0,           # permitted corridor: |cross-track| + body radius <= 2.0 m
    # ---- TRUE sensor errors (used only to generate data) ------------
    gnss_white=0.5,                    # GNSS white noise per axis [m]
    gnss_gm=0.3, gnss_tau=30.0,        # GNSS Gauss-Markov error: sigma [m], correlation time [s]
    gyro_n=0.01,                       # gyro noise per sample [rad/s]
    gyro_b0=0.005, gyro_brw=1e-4,      # gyro bias: initial sigma [rad/s], random walk [rad/s/sqrt(s)]
    acc_n=0.05, acc_b=0.02,            # forward accelerometer noise / constant bias [m/s^2]
    wv_n=0.03, ww_n=0.03,              # wheel speed noise [m/s], wheel yaw-rate noise [rad/s]
    w_scale=0.01,                      # per-run wheel-scale error sigma (1 %), not modelled by EKF
    # ---- EKF design values (what the filter THINKS) -----------------
    sig_g=0.6,                         # GNSS sigma per axis used in R [m]  (M3DGR mavros cov: 0.49..3.6 m^2)
    q_p=0.02, q_th=0.003, q_v=0.1, q_b=2e-4,   # process-noise densities (m/sqrt(s), rad/sqrt(s), m/s/sqrt(s), rad/s/sqrt(s))
    R_v=0.04, R_b=0.035,               # wheel-speed sigma, (gyro - wheel yaw rate) pseudo-measurement sigma
    P0_th=0.03, P0_v=0.05, P0_b=0.005, # initial std of heading, speed, gyro bias
    # ---- trust / recovery logic -------------------------------------
    gate=9.21,                         # chi-square 99 %, 2 dof
    timeout=1.0,                       # E1: no GNSS fix for 1.0 s -> exclude
    gate_fails=3,                      # E2: 3 consecutive fixes rejected by the gate -> exclude
    Tw_exc=10.0, tau_exc=1.8,          # E3: 10 s motion-consistency test, threshold [m]
    e3_count=2,                        #     must fail at 2 consecutive 1 Hz checks
    Tw_rec=3.0, tau_rec=1.6,           # recovery motion-consistency test: window [s], threshold [m]
    q_dr=0.06,                         # allowed growth of DR position uncertainty while GNSS is excluded [m/s]
    T_fix=5.0,                         # rule 1: fixed waiting time with continuous fix availability [s]
    N_pass=5,                          # rules 2 and 3: consecutive passing 1 Hz checks
    T_ramp=5.0, w0=0.1,                # rule 3: GNSS weight ramps w0 -> 1 over T_ramp (R_eff = R / w)
    N_reset=10, reset_floor=0.3, reset_th_floor=0.03,  # reset: last 10 fixes, extra sigma [m], heading sigma floor [rad]
    u_stop=0.8,                        # supervisor: stop when DR uncertainty reaches 0.8 m
    H=10.0,                            # horizon for "premature readmission" [s]
)
R_BODY = 0.5 * math.hypot(CFG["length"], CFG["width"])      # circumscribed radius of the body, 0.375 m
CT_LIMIT = CFG["corridor_half_width"] - R_BODY                # true cross-track limit for the body centre

# =====================================================================
# 2. ROUTE  (straights + four right-angle turns, 180 m)
# =====================================================================
WP = np.array([[0, 0], [60, 0], [60, 25], [30, 25], [30, 50], [70, 50]], float)
_vec = np.diff(WP, axis=0)
SEG_LEN = np.hypot(_vec[:, 0], _vec[:, 1])
SEG_DIR = _vec / SEG_LEN[:, None]
CUM = np.concatenate([[0], np.cumsum(SEG_LEN)])
S_TOT = CUM[-1]
CORNERS = CUM[1:-1]


def point_at(s):
    i = min(max(int(np.searchsorted(CUM, s, side="right")) - 1, 0), len(SEG_LEN) - 1)
    return WP[i] + (min(s, S_TOT) - CUM[i]) * SEG_DIR[i]


def cross_track(p):
    d = p - WP[:-1]
    u = np.clip(np.sum(d * SEG_DIR, 1), 0, SEG_LEN)
    return float(np.min(np.hypot(*(p - (WP[:-1] + u[:, None] * SEG_DIR)).T)))


def project_forward(p, s_prev):
    """Route progress from the ESTIMATED position: nearest point on the route among points within +-6 m of the
       previous progress. Allowed to move backwards a little so that a GNSS reset that pulls the estimate back
       is followed correctly (a strictly monotone tracker would jump to the next segment)."""
    i0 = min(max(int(np.searchsorted(CUM, s_prev, side="right")) - 1, 0), len(SEG_LEN) - 1)
    best, bd = s_prev, 1e9
    for i in range(max(i0 - 1, 0), min(i0 + 2, len(SEG_LEN))):
        u = float(np.clip(np.dot(p - WP[i], SEG_DIR[i]), 0, SEG_LEN[i]))
        d = float(np.hypot(*(p - (WP[i] + u * SEG_DIR[i]))))
        if abs(CUM[i] + u - s_prev) <= 6.0 and d < bd:
            bd, best = d, CUM[i] + u
    return best


def geom_limit(s, c):
    v = c["v_cruise"]
    for sc in CORNERS:
        if sc - c["turn_before"] <= s <= sc + c["turn_after"]:
            v = c["v_turn"]
    dist = S_TOT - s
    v = min(v, math.sqrt(max(dist - 0.1, 0.0) * c["a_dec"]))       # smooth stop at the end
    return max(v, 0.15) if dist > 0.25 else 0.0


# =====================================================================
# 3. FAULT CONDITIONS (fully deterministic; the seed only changes noise)
# =====================================================================
#   outages : GNSS fixes simply not delivered during [t0, t1)
#   ramps   : GNSS error += rate*(t-t0) [m] along 'dir' for t0<=t<t1, then returns to 0 (clean recovery)
#   slips   : wheel-speed measurement multiplied by 'scale' during [t0, t1)  (encoders over-read; rover really moves at v)
FAULTS = {
    "C0_fault_free":      dict(outages=[], ramps=[], slips=[]),
    "C1_outage":          dict(outages=[(15.0, 27.0)], ramps=[], slips=[]),
    "C2_bias_ramp":       dict(outages=[], ramps=[dict(t0=15.0, t1=35.0, rate=0.2, dir=(0.0, 1.0))], slips=[]),
    "C3_slip_then_gnss":  dict(outages=[(18.0, 40.0)], ramps=[], slips=[dict(t0=18.0, t1=40.0, scale=1.3)]),
    "C4_brief_recovery":  dict(outages=[(15.0, 27.0), (33.0, 48.0)], ramps=[], slips=[]),
}
COND_ORDER = ["C1_outage", "C2_bias_ramp", "C3_slip_then_gnss", "C4_brief_recovery"]
METHODS = ["fixed", "consec", "gradual"]
METHOD_LABEL = {"fixed": "R1 fixed wait", "consec": "R2 consecutive checks", "gradual": "R3 checks + gradual reintro"}


def gnss_fault_intervals(F):
    iv = list(F["outages"]) + [(r["t0"], r["t1"]) for r in F["ramps"]]
    return sorted(iv)


def gnss_fault_in(F, a, b):
    """True if any GNSS fault is active somewhere in (a, b]."""
    return any(t0 < b and t1 > a for t0, t1 in gnss_fault_intervals(F))


def gnss_fault_end(F):
    iv = gnss_fault_intervals(F)
    return max(t1 for _, t1 in iv) if iv else float("nan")


def gnss_bias(F, t):
    b = np.zeros(2)
    for r in F["ramps"]:
        if r["t0"] <= t < r["t1"]:
            b += r["rate"] * (t - r["t0"]) * np.array(r["dir"])
    return b


def in_outage(F, t):
    return any(t0 <= t < t1 for t0, t1 in F["outages"])


def wheel_scale_fault(F, t):
    s = 1.0
    for sl in F["slips"]:
        if sl["t0"] <= t < sl["t1"]:
            s *= sl["scale"]
    return s


# =====================================================================
# 4. ESTIMATOR: 5-state EKF  x = [px, py, heading, speed, gyro bias]
# =====================================================================
class Ekf:
    def __init__(self, x0, P0, c):
        self.x = x0.astype(float).copy()
        self.P = P0.astype(float).copy()
        self.c = c
        self.Q = np.diag([c["q_p"] ** 2, c["q_p"] ** 2, c["q_th"] ** 2, c["q_v"] ** 2, c["q_b"] ** 2]) * c["dt"]
        self.F = np.eye(5)

    def predict(self, w_m, a_m, dt):
        x, F = self.x, self.F
        cs, sn, v = math.cos(x[2]), math.sin(x[2]), x[3]
        F[0, 2] = -v * sn * dt; F[0, 3] = cs * dt
        F[1, 2] = v * cs * dt;  F[1, 3] = sn * dt
        F[2, 4] = -dt
        x[0] += v * cs * dt
        x[1] += v * sn * dt
        x[2] += (w_m - x[4]) * dt
        x[3] += a_m * dt
        self.P = F @ self.P @ F.T + self.Q

    def _scalar(self, i, z, R):
        P = self.P
        K = P[:, i] / (P[i, i] + R)
        self.x += K * (z - self.x[i])
        self.P = P - np.outer(K, P[i, :])
        self.P = 0.5 * (self.P + self.P.T)

    def wheel_update(self, vw):
        self._scalar(3, vw, self.c["R_v"] ** 2)

    def bias_update(self, z):                 # z = gyro - wheel yaw rate  ~ gyro bias
        self._scalar(4, z, self.c["R_b"] ** 2)

    def nis(self, z, Rscale=1.0):
        S = self.P[:2, :2] + np.eye(2) * (self.c["sig_g"] ** 2 * Rscale)
        nu = z - self.x[:2]
        return float(nu @ np.linalg.solve(S, nu))

    def gnss_update(self, z, Rscale=1.0):
        S = self.P[:2, :2] + np.eye(2) * (self.c["sig_g"] ** 2 * Rscale)
        K = self.P[:, :2] @ np.linalg.inv(S)
        self.x += K @ (z - self.x[:2])
        self.P = self.P - K @ self.P[:2, :]
        self.P = 0.5 * (self.P + self.P.T)

    def reset_from_fixes(self, Z):
        """Reset used by EVERY recovery rule. Values come only from measurements:
           position  = mean of last N buffered GNSS fixes,
           pos. var  = sig_g^2/N + reset_floor^2   (receiver sigma from the sensor model + allowance for correlated error),
           heading, speed, gyro bias keep their estimate; heading variance gets a floor.  Cross terms with position are zeroed."""
        c = self.c
        Z = np.asarray(Z)
        self.x[:2] = Z.mean(0)
        self.P[:2, :] = 0.0
        self.P[:, :2] = 0.0
        self.P[0, 0] = self.P[1, 1] = c["sig_g"] ** 2 / len(Z) + c["reset_floor"] ** 2
        self.P[2, 2] = max(self.P[2, 2], c["reset_th_floor"] ** 2)


# =====================================================================
# 5. GNSS TRUST MANAGER (exclusion rules common to all, 3 recovery rules)
# =====================================================================
class Hist:
    """Wheel-rate history for the dead-reckoning (DR) displacement used in the motion-consistency test."""
    def __init__(self):
        self.t, self.th, self.psi, self.ds = [], [], [], []

    def add(self, t, th, psi, ds):
        self.t.append(t); self.th.append(th); self.psi.append(psi); self.ds.append(ds)
        if len(self.t) > 900:
            for l in (self.t, self.th, self.psi, self.ds):
                del l[:-700]


def motion_stat(fixes, hist, t_now, Tw):
    """|| GNSS displacement - DR displacement || over the last Tw seconds. None if not enough data.
       GNSS displacement = mean of fixes in the last 0.35 s minus mean of fixes in the 0.35 s ending Tw earlier.
       DR displacement   = wheel speed integrated along heading = (estimated heading at window start) + (gyro increments)."""
    if len(fixes) < 8 or not hist.t:
        return None
    F = np.array(fixes[-250:])
    ts = F[:, 0]
    e = ts > t_now - 0.35
    s = (ts > t_now - Tw - 0.35) & (ts <= t_now - Tw)
    if e.sum() < 3 or s.sum() < 3:
        return None
    tc_e, tc_s = ts[e].mean(), ts[s].mean()
    dg = F[e, 1:].mean(0) - F[s, 1:].mean(0)
    H_t = np.array(hist.t)
    i0 = int(np.searchsorted(H_t, tc_s))
    i1 = int(np.searchsorted(H_t, tc_e, side="right"))
    if i0 <= 0 or i1 - i0 < 3:
        return None
    th = np.array(hist.th[i0 - 1:i1]); psi = np.array(hist.psi[i0 - 1:i1]); ds = np.array(hist.ds[i0:i1])
    hd = th[0] + (psi[1:] - psi[0])
    dd = np.array([np.sum(ds * np.cos(hd)), np.sum(ds * np.sin(hd))])
    return float(np.hypot(*(dg - dd)))


class Trust:
    TR, RE, EX = "TRUSTED", "REINTRO", "EXCLUDED"

    def __init__(self, method, c, init_fixes, t0):
        self.m, self.c = method, c
        self.state = Trust.TR
        self.fixes = list(init_fixes)
        self.last_fix_t = t0
        self.consec_fail = 0
        self.e3 = 0
        self.t_excl = None
        self.avail_since = None
        self.pass_cnt = 0
        self.t_readmit = None
        self.w = 1.0
        self.stopped = False
        self.events = []          # (kind, t, info)
        self.collect = False
        self.stats = dict(nis=[], m3=[], m10=[], last_nis=float("nan"), last_m=float("nan"))

    # ---- helpers ------------------------------------------------------
    def exclude(self, t, why):
        self.state = Trust.EX
        self.t_excl = t
        self.pass_cnt = 0
        self.avail_since = None
        self.consec_fail = 0
        self.e3 = 0
        self.w = 0.0
        self.events.append(("exclude", t, why))

    def readmit(self, t, ekf, ramp):
        Z = [f[1:] for f in self.fixes[-self.c["N_reset"]:]]
        ekf.reset_from_fixes(Z)
        self.events.append(("readmit", t, "ramp" if ramp else "direct"))
        self.consec_fail = 0
        self.e3 = 0
        self.stopped = False
        self.t_readmit = t
        if ramp:
            self.state, self.w = Trust.RE, self.c["w0"]
        else:
            self.state, self.w = Trust.TR, 1.0

    def u_dr(self, ekf, t):
        P = ekf.P
        extra = self.c["q_dr"] * (t - self.t_excl) if self.state == Trust.EX else 0.0
        return math.sqrt(max(P[0, 0], P[1, 1]) + extra ** 2)

    def mode(self, ekf, t):
        if self.state == Trust.TR:
            self.stopped = False
            return "NOMINAL"
        if self.state == Trust.EX:
            if self.stopped or self.u_dr(ekf, t) >= self.c["u_stop"]:
                self.stopped = True
                return "STOP"
        return "SLOW"

    # ---- events -----------------------------------------------------------
    def add_fix(self, t, z, ekf):
        self.fixes.append((t, z[0], z[1]))
        if len(self.fixes) > 300:
            del self.fixes[:-250]
        self.last_fix_t = t
        if self.state in (Trust.TR, Trust.RE):
            Rs = 1.0 if self.state == Trust.TR else 1.0 / self.w
            nis = ekf.nis(z, Rs)
            if self.collect:
                self.stats["nis"].append(nis)
            self.stats["last_nis"] = nis
            if nis > self.c["gate"]:
                self.consec_fail += 1
                if self.consec_fail >= self.c["gate_fails"]:
                    self.exclude(t, "gate")
            else:
                self.consec_fail = 0
                ekf.gnss_update(z, Rs)

    def tick(self, t):
        if self.state in (Trust.TR, Trust.RE) and t - self.last_fix_t > self.c["timeout"]:
            self.exclude(t, "timeout")
        if self.state == Trust.RE:
            self.w = min(1.0, self.c["w0"] + (1 - self.c["w0"]) * (t - self.t_readmit) / self.c["T_ramp"])
            if self.w >= 1.0:
                self.state = Trust.TR
                self.events.append(("reintro_done", t, ""))

    def _pass_checks(self, t, ekf, hist):
        """Recovery consistency check (b) innovation and (c) motion; (a) availability is tested by the caller."""
        c = self.c
        F = [f for f in self.fixes if f[0] > t - 0.55]
        if len(F) < 4:
            return False
        zbar = np.mean([f[1:] for f in F], axis=0)
        extra = (c["q_dr"] * (t - self.t_excl)) ** 2 if self.state == Trust.EX else 0.0
        S = ekf.P[:2, :2] + np.eye(2) * (c["sig_g"] ** 2 / len(F) + extra)
        nu = zbar - ekf.x[:2]
        nis = float(nu @ np.linalg.solve(S, nu))
        m = motion_stat(self.fixes, hist, t, c["Tw_rec"])
        self.stats["last_nis"], self.stats["last_m"] = nis, (m if m is not None else float("nan"))
        return (nis <= c["gate"]) and (m is not None) and (m <= c["tau_rec"])

    def at_check(self, t, ekf, hist):
        """Called once per second."""
        c = self.c
        n_recent = sum(1 for f in self.fixes if f[0] > t - 1.0)
        avail = n_recent >= 9                                   # (a) >= 9 of 10 expected fixes in the last 1 s
        if self.collect:
            m3, m10 = motion_stat(self.fixes, hist, t, 3.0), motion_stat(self.fixes, hist, t, 10.0)
            if m3 is not None: self.stats["m3"].append(m3)
            if m10 is not None: self.stats["m10"].append(m10)
        if self.state == Trust.TR:
            m = motion_stat(self.fixes, hist, t, c["Tw_exc"]) if avail else None
            self.stats["last_m"] = m if m is not None else float("nan")
            if m is not None and m > c["tau_exc"]:
                self.e3 += 1
                if self.e3 >= c["e3_count"]:
                    self.exclude(t, "motion")
            else:
                self.e3 = 0
        elif self.state == Trust.EX:
            if not avail:
                self.avail_since, self.pass_cnt = None, 0
                return
            if self.avail_since is None:
                self.avail_since = t
            if self.m == "fixed":
                if t - self.avail_since >= c["T_fix"]:
                    self.readmit(t, ekf, ramp=False)
            else:
                self.pass_cnt = self.pass_cnt + 1 if self._pass_checks(t, ekf, hist) else 0
                if self.pass_cnt >= c["N_pass"]:
                    self.readmit(t, ekf, ramp=(self.m == "gradual"))
        elif self.state == Trust.RE:
            if (not avail) or (not self._pass_checks(t, ekf, hist)):
                self.exclude(t, "reintro_fail")


# =====================================================================
# 6. ONE SIMULATION RUN
# =====================================================================
def run(seed, cond, method, c=CFG, collect=False):
    F = FAULTS[cond]
    dt = c["dt"]
    N = int(c["t_max"] / dt)
    we, ge = c["wheel_every"], c["gnss_every"]
    rng = np.random.default_rng(10_000 + seed)       # depends on the seed ONLY
    gyro_n = rng.normal(0, c["gyro_n"], N)
    acc_n = rng.normal(0, c["acc_n"], N)
    brw = rng.normal(0, c["gyro_brw"] * math.sqrt(dt), N)
    nw = N // we + 2
    wv_n = rng.normal(0, c["wv_n"], nw)
    ww_n = rng.normal(0, c["ww_n"], nw)
    ng = N // ge + 2
    gw = rng.normal(0, c["gnss_white"], (ng, 2))
    phi = math.exp(-(ge * dt) / c["gnss_tau"])
    eps = rng.normal(0, c["gnss_gm"] * math.sqrt(1 - phi ** 2), (ng, 2))
    gm = np.zeros((ng, 2)); e = rng.normal(0, c["gnss_gm"], 2)
    for i in range(ng):
        e = phi * e + eps[i]; gm[i] = e
    bg = rng.normal(0, c["gyro_b0"])
    scale_nom = 1 + rng.normal(0, c["w_scale"])
    th0_err = rng.normal(0, c["P0_th"])

    # truth
    p = np.zeros(2); th = 0.0; v = 0.0
    # estimator objects (created at t_init)
    ekf = trust = None
    hist = Hist(); psi = 0.0
    init_fixes = []
    s_prog = 0.0; vcmd = 0.0; wcmd = 0.0; mode = "NOMINAL"
    k_init = int(round(c["t_init"] / dt))
    L = c["lookahead"]
    # metrics
    t_stop = t_slow = dep_time = 0.0; dep_events = 0; outside = False; max_ct = 0.0
    done = False; t_done = float("nan")
    rows = []
    for k in range(N):
        t = k * dt
        # ---------- controller (20 Hz), uses the ESTIMATE only ----------
        if ekf is not None and k % we == 0:
            xh = ekf.x
            s_prog = project_forward(xh[:2], s_prog)
            mode = trust.mode(ekf, t)
            vl = geom_limit(s_prog, c)
            vcmd = 0.0 if mode == "STOP" else (min(vl, c["v_slow"]) if mode == "SLOW" else vl)
            tgt = point_at(min(s_prog + L, S_TOT))
            al = math.atan2(tgt[1] - xh[1], tgt[0] - xh[0]) - xh[2]
            al = (al + math.pi) % (2 * math.pi) - math.pi
            wcmd = float(np.clip(c["k_head"] * al, -c["w_max"], c["w_max"])) if vcmd > 0 else 0.0
            if mode == "STOP":
                t_stop += we * dt
            elif mode == "SLOW" and vcmd > 0:
                t_slow += we * dt
        if k < k_init:
            vcmd = wcmd = 0.0
        # ---------- true motion ----------
        a = float(np.clip((vcmd - v) / dt, -c["a_dec"], c["a_acc"]))
        v = max(0.0, v + a * dt)
        th += wcmd * dt
        p[0] += v * math.cos(th) * dt
        p[1] += v * math.sin(th) * dt
        bg += brw[k]
        w_m = wcmd + bg + gyro_n[k]                    # gyro
        a_m = a + c["acc_b"] + acc_n[k]                # forward accelerometer
        # ---------- GNSS measurement (generated from TRUE position) ----------
        z = None
        if k % ge == 0:
            gi = k // ge
            if not in_outage(F, t):
                z = p + gnss_bias(F, t) + gw[gi] + gm[gi]
        if ekf is None:
            if z is not None:
                init_fixes.append((t, z[0], z[1]))
            if k == k_init - 1 or (k + 1) == k_init:
                zbar = np.mean([f[1:] for f in init_fixes], axis=0)
                x0 = np.array([zbar[0], zbar[1], 0.0 + th0_err, 0.0, 0.0])
                P0 = np.diag([c["sig_g"] ** 2 / len(init_fixes) + c["reset_floor"] ** 2] * 2 +
                             [c["P0_th"] ** 2, c["P0_v"] ** 2, c["P0_b"] ** 2])
                ekf = Ekf(x0, P0, c)
                trust = Trust(method, c, init_fixes, t)
                trust.collect = collect
            continue
        # ---------- estimator ----------
        ekf.predict(w_m, a_m, dt)
        psi += (w_m - ekf.x[4]) * dt
        if k % we == 0:
            wi = k // we
            vw = v * scale_nom * wheel_scale_fault(F, t) + wv_n[wi]
            ww = wcmd + ww_n[wi]
            ekf.wheel_update(vw)
            ekf.bias_update(w_m - ww)
            hist.add(t, ekf.x[2], psi, vw * we * dt)
        if z is not None:
            trust.add_fix(t, z, ekf)
        trust.tick(t)
        if k % int(1.0 / dt) == 0:
            trust.at_check(t, ekf, hist)
        # ---------- evaluation (uses TRUE state) ----------
        if k % we == 0:
            ect = cross_track(p)
            max_ct = max(max_ct, ect)
            out = ect > CT_LIMIT
            if out:
                dep_time += we * dt
                if not outside:
                    dep_events += 1
            outside = out
        if k % 10 == 0:
            rows.append((t, p[0], p[1], ekf.x[0], ekf.x[1],
                         math.hypot(p[0] - ekf.x[0], p[1] - ekf.x[1]),
                         math.sqrt(0.5 * (ekf.P[0, 0] + ekf.P[1, 1])),
                         trust.u_dr(ekf, t),
                         {"TRUSTED": 0, "REINTRO": 1, "EXCLUDED": 2}[trust.state],
                         trust.w if trust.state != Trust.EX else 0.0,
                         vcmd, v, cross_track(p),
                         {"NOMINAL": 0, "SLOW": 1, "STOP": 2}[mode],
                         float(np.hypot(*gnss_bias(F, t))),
                         1.0 if (gnss_fault_in(F, t - 1e-9, t + 1e-9)) else 0.0,
                         ekf.x[2], th))
        if S_TOT - s_prog < 0.25 and v < 0.02:
            done = True; t_done = t
            break
    # ---------- post-processing ----------
    log = np.array(rows)
    ev = trust.events
    readmits = [e[1] for e in ev if e[0] == "readmit"]
    excl = [(e[1], e[2]) for e in ev if e[0] == "exclude"]
    prem = sum(1 for tr in readmits if gnss_fault_in(F, tr, tr + c["H"]))
    fend = gnss_fault_end(F)
    latency = (readmits[-1] - fend) if (readmits and not math.isnan(fend) and readmits[-1] >= fend) else float("nan")
    false_excl = sum(1 for te, _ in excl if not gnss_fault_in(F, te - 2.0, te))
    # estimation error just after each readmission (max over the next 5 s)
    post_err = []
    for tr in readmits:
        sel = (log[:, 0] >= tr) & (log[:, 0] <= tr + 5.0)
        if sel.any():
            post_err.append(float(log[sel, 5].max()))
    completed = bool(done and np.hypot(*(p - WP[-1])) <= 1.0)
    m = dict(seed=seed, cond=cond, method=method, completed=int(completed),
             t_complete=t_done if done else float("nan"),
             dep_events=dep_events, dep_time=dep_time, max_ct=max_ct,
             t_stop=t_stop, t_slow=t_slow,
             n_excl=len(excl), n_readmit=len(readmits), n_premature=prem,
             false_excl=false_excl, latency=latency,
             post_err=(max(post_err) if post_err else float("nan")),
             final_err=float(np.hypot(*(p - WP[-1]))))
    out = dict(metrics=m, log=log, events=ev)
    if collect:
        out["stats"] = trust.stats
    return out


# =====================================================================
# 7. PLOTS
# =====================================================================
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def draw_corridor(ax, W=None):
    W = CFG["corridor_half_width"] if W is None else W
    xs = np.linspace(-6, 78, 700); ys = np.linspace(-6, 58, 520)
    X, Y = np.meshgrid(xs, ys)
    D = np.full_like(X, 1e9)
    for i in range(len(SEG_LEN)):
        dx, dy = X - WP[i, 0], Y - WP[i, 1]
        u = np.clip(dx * SEG_DIR[i, 0] + dy * SEG_DIR[i, 1], 0, SEG_LEN[i])
        D = np.minimum(D, np.hypot(dx - u * SEG_DIR[i, 0], dy - u * SEG_DIR[i, 1]))
    ax.contourf(X, Y, D, levels=[0, W], colors=["#cfe3f5"], alpha=0.8, zorder=0)
    ax.contour(X, Y, D, levels=[W], colors=["#2b6cb0"], linewidths=1.0, linestyles="-", zorder=1)
    ax.contour(X, Y, D, levels=[CT_LIMIT], colors=["#c05621"], linewidths=0.8, linestyles=":", zorder=1)
    ax.plot(WP[:, 0], WP[:, 1], "k--", lw=0.9, zorder=2)


def plot_faultfree(logs, fname):
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw=dict(width_ratios=[1.6, 1]))
    a = ax[0]
    draw_corridor(a)
    for i, lg in enumerate(logs):
        a.plot(lg[:, 1], lg[:, 2], color="#2f855a", lw=1.3, label="true trajectory" if i == 0 else None, zorder=3)
        a.plot(lg[:, 3], lg[:, 4], color="#d53f8c", lw=0.9, ls="--", label="estimated trajectory" if i == 0 else None, zorder=4)
    a.plot([], [], "k--", lw=0.9, label="route (centre line)")
    a.plot([], [], color="#2b6cb0", lw=1, label="corridor edge (half-width 2.0 m)")
    a.plot([], [], color="#c05621", lw=1, ls=":", label=f"limit for body centre ({CT_LIMIT:.3f} m)")
    a.plot(*WP[0], "go", ms=8, zorder=5); a.plot(*WP[-1], "rs", ms=8, zorder=5)
    a.set_aspect("equal"); a.set_xlabel("East [m]"); a.set_ylabel("North [m]")
    a.set_title(f"Fault-free run: route, corridor, true and estimated trajectory ({len(logs)} seeds overlaid)")
    a.legend(loc="upper left", fontsize=8); a.grid(alpha=0.3)
    b = ax[1]
    lg = logs[0]
    b.plot(lg[:, 0], lg[:, 5], label="position error |est-true| [m]")
    b.plot(lg[:, 0], lg[:, 6], label="EKF sigma_pos [m]")
    b.plot(lg[:, 0], lg[:, 12], label="true cross-track [m]")
    b.plot(lg[:, 0], lg[:, 10] / 5, label="commanded speed / 5 [m/s]")
    b.axhline(CT_LIMIT, color="#c05621", ls=":", lw=1)
    b.set_xlabel("time [s]"); b.set_title("Seed 0"); b.legend(fontsize=8); b.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(PLOTS, fname), dpi=150); plt.close(fig)


COL = {"fixed": "#d97706", "consec": "#2563eb", "gradual": "#059669"}


def plot_event(cond, runs, fname):
    """runs: dict method -> run output for the same seed."""
    plt = _plt()
    F = FAULTS[cond]
    fig, ax = plt.subplots(7, 1, figsize=(11, 15), sharex=True)
    tmax = 0
    for m, r in runs.items():
        lg = r["log"]
        ax[0].plot(lg[:, 0], lg[:, 5], color=COL[m], label=METHOD_LABEL[m])
        ax[1].plot(lg[:, 0], lg[:, 6], color=COL[m], label=f"{m}: EKF sigma_pos")
        ax[1].plot(lg[:, 0], lg[:, 7], color=COL[m], ls="--", lw=0.9, label=f"{m}: DR uncertainty u_dr")
        acc = np.where(lg[:, 8] == 2, 0.0, np.where(lg[:, 8] == 1, lg[:, 9], 1.0))
        ax[2].plot(lg[:, 0], acc + {"fixed": 0.02, "consec": 0.0, "gradual": -0.02}[m], color=COL[m], drawstyle="steps-post")
        ax[3].plot(lg[:, 0], lg[:, 10], color=COL[m])
        ax[4].plot(lg[:, 0], lg[:, 12], color=COL[m])
        ax[5].plot(lg[:, 0], np.degrees(lg[:, 16] - lg[:, 17]), color=COL[m])
        ax[6].plot(lg[:, 0], lg[:, 14], color="k", lw=0.8)
        for e in r["events"]:
            if e[0] == "readmit":
                for a in ax[:6]:
                    a.axvline(e[1], color=COL[m], ls=":", lw=1)
        tmax = max(tmax, lg[-1, 0])
    for t0, t1 in F["outages"]:
        for a in ax:
            a.axvspan(t0, t1, color="#e53e3e", alpha=0.10)
    for rmp in F["ramps"]:
        for a in ax:
            a.axvspan(rmp["t0"], rmp["t1"], color="#9f7aea", alpha=0.12)
    for sl in F["slips"]:
        for a in ax:
            a.axvspan(sl["t0"], sl["t1"], color="#ed8936", alpha=0.08)
    ax[0].set_ylabel("position error [m]"); ax[0].legend(fontsize=8, ncol=3)
    ax[1].set_ylabel("uncertainty [m]"); ax[1].legend(fontsize=7, ncol=3)
    ax[2].set_ylabel("GNSS acceptance\n(1 = full, 0 = excluded)"); ax[2].set_ylim(-0.1, 1.1)
    ax[3].set_ylabel("commanded speed [m/s]")
    ax[4].set_ylabel("true cross-track [m]"); ax[4].axhline(CT_LIMIT, color="#c05621", ls=":"); ax[4].text(0.5, CT_LIMIT + 0.03, "corridor limit", fontsize=8, color="#c05621")
    ax[5].set_ylabel("heading error\nest - true [deg]")
    ax[6].set_ylabel("injected GNSS bias [m]"); ax[6].set_xlabel("time [s]")
    iv = gnss_fault_intervals(F)
    ax[6].set_xlim(5, min(tmax, max(t1 for _, t1 in iv) + 45))
    for a in ax:
        a.grid(alpha=0.3)
    fig.suptitle(f"{cond}: red = GNSS outage, purple = bias ramp, orange = wheel slip; dotted verticals = readmission", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(PLOTS, fname), dpi=140); plt.close(fig)


def plot_traj(cond, runs, fname):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(9, 6))
    draw_corridor(ax)
    for m, r in runs.items():
        ax.plot(r["log"][:, 1], r["log"][:, 2], color=COL[m], lw=1.4, label=f"true path, {METHOD_LABEL[m]}")
    ax.set_aspect("equal"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    ax.set_title(f"{cond}: true paths of the three rules (same seed)")
    fig.tight_layout(); fig.savefig(os.path.join(PLOTS, fname), dpi=140); plt.close(fig)


def plot_summary(table, fname):
    plt = _plt()
    keys = [("t_complete", "completion time [s]"), ("t_stop", "stopped time [s]"),
            ("t_slow", "reduced-speed time [s]"), ("dep_time", "time outside corridor [s]")]
    fig, ax = plt.subplots(1, 4, figsize=(16, 4))
    w = 0.25
    for j, (key, lab) in enumerate(keys):
        for i, m in enumerate(METHODS):
            mu = [table[(cnd, m)][key + "_mean"] for cnd in COND_ORDER]
            sd = [table[(cnd, m)][key + "_sd"] for cnd in COND_ORDER]
            ax[j].bar(np.arange(4) + (i - 1) * w, mu, w, yerr=sd, color=COL[m], label=METHOD_LABEL[m], capsize=2)
        ax[j].set_xticks(range(4)); ax[j].set_xticklabels(["C1", "C2", "C3", "C4"]); ax[j].set_title(lab)
        ax[j].grid(alpha=0.3, axis="y")
    ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(PLOTS, fname), dpi=140); plt.close(fig)


# =====================================================================
# 8. EXPERIMENT DRIVER
# =====================================================================
def nanmean(x): return float(np.nanmean(x)) if np.any(~np.isnan(x)) else float("nan")
def nansd(x): return float(np.nanstd(x, ddof=1)) if np.sum(~np.isnan(x)) > 1 else float("nan")


def write_settings():
    doc = dict(config=CFG, derived=dict(body_circumscribed_radius_m=R_BODY, cross_track_limit_for_body_centre_m=CT_LIMIT,
                                         route_waypoints=WP.tolist(), route_length_m=float(S_TOT)),
               faults={k: json.loads(json.dumps(v)) for k, v in FAULTS.items()})
    with open(os.path.join(RES, "settings_and_faults.json"), "w") as f:
        json.dump(doc, f, indent=2)
    with open(os.path.join(RES, "fault_table.md"), "w") as f:
        f.write("| Condition | Fault | Start [s] | End [s] | Magnitude | Direction/notes |\n|---|---|---|---|---|---|\n")
        for k, F in FAULTS.items():
            if k == "C0_fault_free":
                f.write(f"| {k} | none | - | - | - | - |\n"); continue
            for t0, t1 in F["outages"]:
                f.write(f"| {k} | GNSS outage (no fixes) | {t0} | {t1} | duration {t1 - t0:.0f} s | clean fixes resume at {t1} s |\n")
            for r in F["ramps"]:
                f.write(f"| {k} | GNSS bias ramp | {r['t0']} | {r['t1']} | {r['rate']} m/s, peak {r['rate'] * (r['t1'] - r['t0']):.1f} m | direction {r['dir']} (left of route on the first straight); bias drops to 0 at {r['t1']} s |\n")
            for s in F["slips"]:
                f.write(f"| {k} | wheel slip (encoders over-read) | {s['t0']} | {s['t1']} | speed scale x{s['scale']} | rover moves at true speed; wheel speed reads {int((s['scale'] - 1) * 100)} % high |\n")


def cmd_faultfree():
    write_settings()
    outs = [run(s, "C0_fault_free", "consec") for s in range(5)]
    plot_faultfree([o["log"] for o in outs], "01_fault_free_route_corridor_trajectories.png")
    for o in outs:
        m = o["metrics"]
        print(f"seed {m['seed']}: completed={m['completed']} T={m['t_complete']:.1f}s max_ct={m['max_ct']:.2f}m "
              f"dep={m['dep_events']} false_excl={m['false_excl']} final_err={m['final_err']:.2f}m")


def cmd_calibrate(n=40):
    nis, m3, m10, fe, ect, perr = [], [], [], 0, [], []
    for s in range(100, 100 + n):
        o = run(s, "C0_fault_free", "consec", collect=True)
        st = o["stats"]; nis += st["nis"]; m3 += st["m3"]; m10 += st["m10"]
        fe += o["metrics"]["false_excl"]; ect.append(o["metrics"]["max_ct"]); perr.append(np.mean(o["log"][:, 5]))
    nis, m3, m10 = map(np.array, (nis, m3, m10))
    print(f"fault-free calibration over {n} seeds")
    print(f"  fix NIS: mean {nis.mean():.2f} (ideal 2.0), 99th pct {np.percentile(nis, 99):.1f} (gate 9.21), frac>gate {np.mean(nis > 9.21):.4f}")
    print(f"  motion stat 3 s : median {np.median(m3):.2f}, 99th {np.percentile(m3, 99):.2f}, max {m3.max():.2f}  (tau_rec = {CFG['tau_rec']})")
    print(f"  motion stat 10 s: median {np.median(m10):.2f}, 99th {np.percentile(m10, 99):.2f}, max {m10.max():.2f}  (tau_exc = {CFG['tau_exc']})")
    print(f"  false exclusions: {fe} in {n} runs; max cross-track {np.max(ect):.2f} m (limit {CT_LIMIT:.2f}); mean pos error {np.mean(perr):.2f} m")


def _job(a):
    s, cnd, m = a
    o = run(s, cnd, m)
    return o


def cmd_all(n_seeds=20):
    write_settings()
    t0 = time.time()
    jobs = [(s, cnd, m) for cnd in ["C0_fault_free"] + COND_ORDER for m in METHODS for s in range(n_seeds)]
    outs = {}
    for i, j in enumerate(jobs):
        outs[j] = run(*j)
        if i % 20 == 0:
            print(f"  {i}/{len(jobs)} runs, {time.time() - t0:.0f}s", flush=True)
    # ---- per-run csv ----
    keys = list(outs[jobs[0]]["metrics"].keys())
    with open(os.path.join(RES, "per_run_metrics.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(keys)
        for j in jobs:
            w.writerow([outs[j]["metrics"][k] for k in keys])
    # ---- aggregate ----
    table = {}
    for cnd in ["C0_fault_free"] + COND_ORDER:
        for m in METHODS:
            M = [outs[(s, cnd, m)]["metrics"] for s in range(n_seeds)]
            g = lambda k: np.array([x[k] for x in M], float)
            row = dict(n=len(M), completed=float(np.mean(g("completed"))), dep_runs=float(np.mean(g("dep_events") > 0)),
                       dep_events_mean=float(g("dep_events").mean()), max_ct_mean=float(g("max_ct").mean()), max_ct_max=float(g("max_ct").max()),
                       n_excl_mean=float(g("n_excl").mean()), n_readmit_mean=float(g("n_readmit").mean()),
                       n_prem_mean=float(g("n_premature").mean()), prem_runs=float(np.mean(g("n_premature") > 0)),
                       false_excl_mean=float(g("false_excl").mean()), latency_mean=nanmean(g("latency")), latency_sd=nansd(g("latency")),
                       post_err_mean=nanmean(g("post_err")), final_err_mean=float(g("final_err").mean()))
            for k in ("t_complete", "t_stop", "t_slow", "dep_time"):
                row[k + "_mean"], row[k + "_sd"] = nanmean(g(k)), nansd(g(k))
            table[(cnd, m)] = row
    base = table[("C0_fault_free", "consec")]["t_complete_mean"]
    # ---- results table (csv + markdown) ----
    cols = ["condition", "rule", "route completed [%]", "runs with corridor departure [%]", "departure time [s]", "max cross-track [m]",
            "stopped time [s]", "reduced-speed time [s]", "completion time [s]", "delay vs fault-free [s]",
            "readmissions", "premature readmissions (fault within 10 s)", "readmission latency after fault end [s]", "max est. error 5 s after readmit [m]"]
    lines = []
    for cnd in ["C0_fault_free"] + COND_ORDER:
        for m in METHODS:
            r = table[(cnd, m)]
            lines.append([cnd, METHOD_LABEL[m], f"{100 * r['completed']:.0f}", f"{100 * r['dep_runs']:.0f}",
                          f"{r['dep_time_mean']:.1f} ± {r['dep_time_sd']:.1f}", f"{r['max_ct_mean']:.2f} (max {r['max_ct_max']:.2f})",
                          f"{r['t_stop_mean']:.1f} ± {r['t_stop_sd']:.1f}", f"{r['t_slow_mean']:.1f} ± {r['t_slow_sd']:.1f}",
                          f"{r['t_complete_mean']:.1f} ± {r['t_complete_sd']:.1f}", f"{r['t_complete_mean'] - base:+.1f}",
                          f"{r['n_readmit_mean']:.2f}", f"{r['n_prem_mean']:.2f} ({100 * r['prem_runs']:.0f}% of runs)",
                          f"{r['latency_mean']:.1f} ± {r['latency_sd']:.1f}" if not math.isnan(r['latency_mean']) else "-",
                          f"{r['post_err_mean']:.2f}" if not math.isnan(r['post_err_mean']) else "-"])
    with open(os.path.join(RES, "results_table.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols); w.writerows(lines)
    with open(os.path.join(RES, "results_table.md"), "w") as f:
        f.write(f"Mean ± sd over {n_seeds} seeds (same seeds for every rule). Fault-free reference completion time = {base:.1f} s.\n\n")
        f.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
        for l in lines:
            f.write("| " + " | ".join(l) + " |\n")
    # ---- plots ----
    plot_summary(table, "07_summary_bars.png")
    for ci, cnd in enumerate(COND_ORDER):
        tc = np.array([outs[(s, cnd, "consec")]["metrics"]["t_complete"] for s in range(n_seeds)])
        med = int(np.nanargmin(np.abs(tc - np.nanmedian(tc))))
        runs = {m: outs[(med, cnd, m)] for m in METHODS}
        plot_event(cnd, runs, f"0{ci + 2}_{cnd}_event_seed{med}.png")
        plot_traj(cnd, runs, f"0{ci + 2}_{cnd}_trajectories_seed{med}.png")
        print(f"{cnd}: representative seed {med}")
        for m in METHODS:
            print("   ", m, [(e[0], round(e[1], 1), e[2]) for e in runs[m]["events"]])
    plot_faultfree([outs[(s, "C0_fault_free", "consec")]["log"] for s in range(5)], "01_fault_free_route_corridor_trajectories.png")
    print("done in %.0f s" % (time.time() - t0))
    return table, outs


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    {"faultfree": cmd_faultfree, "calibrate": cmd_calibrate, "all": cmd_all}[cmd]()
