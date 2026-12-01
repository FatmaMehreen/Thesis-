#!/usr/bin/env python3
"""
rover_sim_v2.py - supervisor feedback round 2
=============================================
Builds on the FROZEN baseline (rover_sim_baseline.py = the simulator that produced the first results).
Nothing in the baseline physics, filter, thresholds or recovery rules is changed. v2 adds:

  1. a class-based simulator `Sim` that can be cloned mid-run (state snapshot) and given a motion-policy override
  2. revised results table: phase of the FIRST corridor departure (before exclusion / while excluded / after readmission),
     GNSS readmission and motion restart logged as separate events
  3. coverage of the filter's 95 % position ellipse (development seeds 100-119 for tuning, test seeds 0-19 for reporting)
  4. branching experiment: same saved state just before the restart decision -> HOLD / SLOW / RESUME

    python rover_sim_v2.py regress     # v2 must reproduce the baseline numbers exactly
    python rover_sim_v2.py table       # 300 runs -> results_table_v2.*, first-departure phase, events
    python rover_sim_v2.py coverage    # development runs -> tuned uncertainty model -> coverage on test seeds
    python rover_sim_v2.py branch      # branching experiment + 2 annotated plots
"""
import copy, csv, json, math, os, pickle, sys, time
import numpy as np
import rover_sim_baseline as B

HERE = os.path.dirname(os.path.abspath(__file__))
PLOTS, RES = B.PLOTS, B.RES
CACHE = os.environ.get("ROVER_CACHE", "/tmp/rover_cache")
os.makedirs(CACHE, exist_ok=True)
CHI2_95 = 5.991            # chi-square, 2 dof, 95 %
COLS = ["t", "px", "py", "ex", "ey", "perr", "sig", "u_dr", "state", "w", "vcmd", "v", "ect", "mode", "bias", "fault",
        "estH", "trueH", "P00", "P01", "P11", "dx", "dy", "tsince", "s_true", "s_est"]
C = {n: i for i, n in enumerate(COLS)}


# =====================================================================
# 1. Sim: same equations as baseline run(), written as a stepping object
# =====================================================================
class Sim:
    def __init__(self, seed, F, method, c=B.CFG):
        self.c, self.F, self.method, self.seed = c, F, method, seed
        dt = c["dt"]; N = int(c["t_max"] / dt); self.N = N
        we, ge = c["wheel_every"], c["gnss_every"]
        rng = np.random.default_rng(10_000 + seed)          # identical draw order to the baseline
        self.gyro_n = rng.normal(0, c["gyro_n"], N)
        self.acc_n = rng.normal(0, c["acc_n"], N)
        self.brw = rng.normal(0, c["gyro_brw"] * math.sqrt(dt), N)
        nw = N // we + 2
        self.wv_n = rng.normal(0, c["wv_n"], nw)
        self.ww_n = rng.normal(0, c["ww_n"], nw)
        ng = N // ge + 2
        self.gw = rng.normal(0, c["gnss_white"], (ng, 2))
        phi = math.exp(-(ge * dt) / c["gnss_tau"])
        eps = rng.normal(0, c["gnss_gm"] * math.sqrt(1 - phi ** 2), (ng, 2))
        self.gm = np.zeros((ng, 2)); e = rng.normal(0, c["gnss_gm"], 2)
        for i in range(ng):
            e = phi * e + eps[i]; self.gm[i] = e
        self.bg = rng.normal(0, c["gyro_b0"])
        self.scale_nom = 1 + rng.normal(0, c["w_scale"])
        self.th0_err = rng.normal(0, c["P0_th"])
        self.k = 0
        self.p = np.zeros(2); self.th = 0.0; self.v = 0.0
        self.ekf = self.trust = None
        self.hist = B.Hist(); self.psi = 0.0
        self.init_fixes = []
        self.s_prog = 0.0; self.s_true = 0.0
        self.vcmd = 0.0; self.wcmd = 0.0; self.mode = "NOMINAL"
        self.k_init = int(round(c["t_init"] / dt))
        self.t_stop = self.t_slow = self.t_hold = self.dep_time = 0.0
        self.dep_events = 0; self.outside = False; self.max_ct = 0.0
        self.done = False; self.t_done = float("nan")
        self.rows = []
        # branching
        self.pol = None; self.T_pol = 10.0; self.t_dec = None; self.n_ev_at_arm = 0

    # ---- cloning / branching -------------------------------------------------
    def clone(self):
        o = copy.copy(self)                      # shares the (read-only) noise arrays and config
        o.p = self.p.copy(); o.rows = list(self.rows); o.init_fixes = list(self.init_fixes)
        o.hist = copy.deepcopy(self.hist); o.ekf = copy.deepcopy(self.ekf); o.trust = copy.deepcopy(self.trust)
        return o

    def arm(self, pol, T_pol=10.0):
        """pol in HOLD / SLOW / RESUME. Applies for T_pol seconds from the first GNSS readmission after this call."""
        self.pol, self.T_pol, self.t_dec = pol, T_pol, None
        self.n_ev_at_arm = len(self.trust.events)

    # ---- one 10 ms step ------------------------------------------------------------
    def step(self):
        c = self.c; dt = c["dt"]; we, ge = c["wheel_every"], c["gnss_every"]
        k = self.k; t = k * dt; F = self.F
        if self.ekf is not None and k % we == 0:
            xh = self.ekf.x
            self.s_prog = B.project_forward(xh[:2], self.s_prog)
            self.mode = self.trust.mode(self.ekf, t)
            vl = B.geom_limit(self.s_prog, c)
            vcmd = 0.0 if self.mode == "STOP" else (min(vl, c["v_slow"]) if self.mode == "SLOW" else vl)
            held = False
            if self.pol is not None and self.t_dec is not None and self.t_dec <= t < self.t_dec + self.T_pol:
                if self.pol == "HOLD":
                    vcmd, held = 0.0, True
                elif self.pol == "SLOW":
                    vcmd = min(vcmd, c["v_slow"])
            self.vcmd = vcmd
            tgt = B.point_at(min(self.s_prog + c["lookahead"], B.S_TOT))
            al = math.atan2(tgt[1] - xh[1], tgt[0] - xh[0]) - xh[2]
            al = (al + math.pi) % (2 * math.pi) - math.pi
            self.wcmd = float(np.clip(c["k_head"] * al, -c["w_max"], c["w_max"])) if vcmd > 0 else 0.0
            if self.mode == "STOP":
                self.t_stop += we * dt
            elif self.mode == "SLOW" and vcmd > 0:
                self.t_slow += we * dt
            if held:
                self.t_hold += we * dt
        if k < self.k_init:
            self.vcmd = self.wcmd = 0.0
        a = float(np.clip((self.vcmd - self.v) / dt, -c["a_dec"], c["a_acc"]))
        self.v = max(0.0, self.v + a * dt)
        self.th += self.wcmd * dt
        self.p[0] += self.v * math.cos(self.th) * dt
        self.p[1] += self.v * math.sin(self.th) * dt
        self.bg += self.brw[k]
        w_m = self.wcmd + self.bg + self.gyro_n[k]
        a_m = a + c["acc_b"] + self.acc_n[k]
        z = None
        if k % ge == 0:
            gi = k // ge
            if not B.in_outage(F, t):
                z = self.p + B.gnss_bias(F, t) + self.gw[gi] + self.gm[gi]
        if self.ekf is None:
            if z is not None:
                self.init_fixes.append((t, z[0], z[1]))
            if k == self.k_init - 1:
                zbar = np.mean([f[1:] for f in self.init_fixes], axis=0)
                x0 = np.array([zbar[0], zbar[1], 0.0 + self.th0_err, 0.0, 0.0])
                P0 = np.diag([c["sig_g"] ** 2 / len(self.init_fixes) + c["reset_floor"] ** 2] * 2 +
                             [c["P0_th"] ** 2, c["P0_v"] ** 2, c["P0_b"] ** 2])
                self.ekf = B.Ekf(x0, P0, c)
                self.trust = B.Trust(self.method, c, self.init_fixes, t)
            self.k += 1
            return True
        ekf, trust = self.ekf, self.trust
        ekf.predict(w_m, a_m, dt)
        self.psi += (w_m - ekf.x[4]) * dt
        if k % we == 0:
            wi = k // we
            vw = self.v * self.scale_nom * B.wheel_scale_fault(F, t) + self.wv_n[wi]
            ww = self.wcmd + self.ww_n[wi]
            ekf.wheel_update(vw)
            ekf.bias_update(w_m - ww)
            self.hist.add(t, ekf.x[2], self.psi, vw * we * dt)
        if z is not None:
            trust.add_fix(t, z, ekf)
        trust.tick(t)
        if k % int(1.0 / dt) == 0:
            trust.at_check(t, ekf, self.hist)
        if self.pol is not None and self.t_dec is None:
            for ev in trust.events[self.n_ev_at_arm:]:
                if ev[0] == "readmit":
                    self.t_dec = ev[1]; break
        if k % we == 0:
            ect = B.cross_track(self.p)
            self.max_ct = max(self.max_ct, ect)
            out = ect > B.CT_LIMIT
            if out:
                self.dep_time += we * dt
                if not self.outside:
                    self.dep_events += 1
            self.outside = out
        if k % 10 == 0:
            P = ekf.P
            self.s_true = B.project_forward(self.p, self.s_true)
            ts = (t - trust.t_excl) if trust.state == B.Trust.EX else 0.0
            self.rows.append((t, self.p[0], self.p[1], ekf.x[0], ekf.x[1],
                              math.hypot(self.p[0] - ekf.x[0], self.p[1] - ekf.x[1]),
                              math.sqrt(0.5 * (P[0, 0] + P[1, 1])), trust.u_dr(ekf, t),
                              {"TRUSTED": 0, "REINTRO": 1, "EXCLUDED": 2}[trust.state],
                              trust.w if trust.state != B.Trust.EX else 0.0,
                              self.vcmd, self.v, B.cross_track(self.p),
                              {"NOMINAL": 0, "SLOW": 1, "STOP": 2}[self.mode],
                              float(np.hypot(*B.gnss_bias(F, t))),
                              1.0 if B.gnss_fault_in(F, t - 1e-9, t + 1e-9) else 0.0,
                              ekf.x[2], self.th, P[0, 0], P[0, 1], P[1, 1],
                              self.p[0] - ekf.x[0], self.p[1] - ekf.x[1], ts, self.s_true, self.s_prog))
        if B.S_TOT - self.s_prog < 0.25 and self.v < 0.02:
            self.done = True; self.t_done = t
            self.k += 1
            return False
        self.k += 1
        return self.k < self.N


def finalize(sim):
    """Same post-processing as baseline run()."""
    c, F = sim.c, sim.F
    log = np.array(sim.rows)
    ev = sim.trust.events
    readmits = [e[1] for e in ev if e[0] == "readmit"]
    excl = [(e[1], e[2]) for e in ev if e[0] == "exclude"]
    prem = sum(1 for tr in readmits if B.gnss_fault_in(F, tr, tr + c["H"]))
    fend = B.gnss_fault_end(F)
    latency = (readmits[-1] - fend) if (readmits and not math.isnan(fend) and readmits[-1] >= fend) else float("nan")
    false_excl = sum(1 for te, _ in excl if not B.gnss_fault_in(F, te - 2.0, te))
    post = []
    for tr in readmits:
        sel = (log[:, 0] >= tr) & (log[:, 0] <= tr + 5.0)
        if sel.any():
            post.append(float(log[sel, 5].max()))
    completed = bool(sim.done and np.hypot(*(sim.p - B.WP[-1])) <= 1.0)
    m = dict(seed=sim.seed, method=sim.method, completed=int(completed),
             t_complete=sim.t_done if sim.done else float("nan"),
             dep_events=sim.dep_events, dep_time=sim.dep_time, max_ct=sim.max_ct,
             t_stop=sim.t_stop, t_slow=sim.t_slow, n_excl=len(excl), n_readmit=len(readmits), n_premature=prem,
             false_excl=false_excl, latency=latency, post_err=(max(post) if post else float("nan")),
             final_err=float(np.hypot(*(sim.p - B.WP[-1]))))
    return dict(metrics=m, log=log, events=list(ev))


def run_full(seed, F, method, c=B.CFG):
    s = Sim(seed, F, method, c)
    while s.step():
        pass
    return finalize(s)


# =====================================================================
# 2. event / phase analysis
# =====================================================================
def analyse(log, events):
    ect = log[:, C["ect"]]; t = log[:, C["t"]]
    idx = np.where(ect > B.CT_LIMIT)[0]
    first_dep, phase = float("nan"), "none"
    if len(idx):
        first_dep = float(t[idx[0]]); last = None
        for ev in events:
            if ev[0] in ("exclude", "readmit") and ev[1] <= first_dep:
                last = ev[0]
        phase = "before exclusion" if last is None else ("while excluded" if last == "exclude" else "after readmission")
    readm = [e[1] for e in events if e[0] == "readmit"]
    t_readmit = readm[-1] if readm else float("nan")
    # motion restart from a stop: first row with commanded speed > 0.05 after a STOP
    mode = log[:, C["mode"]]; vcmd = log[:, C["vcmd"]]; state = log[:, C["state"]]
    restart = float("nan"); was = False
    for i in range(len(t)):
        if mode[i] == 2:
            was = True
        elif was and vcmd[i] > 0.05:
            restart = float(t[i]); break
    full = float("nan")
    if readm:
        sel = np.where((t >= t_readmit) & (mode == 0) & (state == 0))[0]
        if len(sel):
            full = float(t[sel[0]])
    return dict(first_dep=first_dep, dep_phase=phase, t_readmit=t_readmit, t_restart_from_stop=restart, t_full_speed=full)


# =====================================================================
# 3. commands
# =====================================================================
def cmd_regress():
    ok = True
    for (s, cnd, m) in [(0, "C0_fault_free", "consec"), (9, "C2_bias_ramp", "fixed"), (3, "C3_slip_then_gnss", "gradual"),
                        (18, "C4_brief_recovery", "fixed"), (19, "C1_outage", "consec")]:
        a = B.run(s, cnd, m)["metrics"]
        b = run_full(s, B.FAULTS[cnd], m)["metrics"]
        same = all((a[k] == b[k]) or (isinstance(a[k], float) and math.isnan(a[k]) and math.isnan(b[k])) or
                   (isinstance(a[k], float) and abs(a[k] - b[k]) < 1e-9) for k in a if k != "cond")
        print(cnd, m, "seed", s, "IDENTICAL to baseline" if same else "DIFFERENT", "" if same else (a, b))
        ok &= same
    print("regression:", "PASS" if ok else "FAIL")


def _one(args):
    s, cnd, m = args
    return (s, cnd, m), run_full(s, B.FAULTS[cnd], m)


def cmd_table(n_seeds=20):
    t0 = time.time()
    jobs = [(s, cnd, m) for cnd in ["C0_fault_free"] + B.COND_ORDER for m in B.METHODS for s in range(n_seeds)]
    outs = {}
    for i, j in enumerate(jobs):
        key, o = _one(j); outs[key] = o
        if i % 25 == 0:
            print(f"{i}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    # float32 cache for the coverage step
    with open(os.path.join(CACHE, "runs_test.pkl"), "wb") as f:
        pickle.dump({k: (v["log"].astype(np.float32), v["events"], v["metrics"]) for k, v in outs.items()}, f)
    rows = []; agg = {}
    for cnd in ["C0_fault_free"] + B.COND_ORDER:
        for m in B.METHODS:
            M = []
            for s in range(n_seeds):
                o = outs[(s, cnd, m)]; a = analyse(o["log"], o["events"]); mt = dict(o["metrics"]); mt.update(a); mt["cond"] = cnd; M.append(mt); rows.append(mt)
            g = lambda k: np.array([x[k] for x in M], float)
            ph = [x["dep_phase"] for x in M]
            agg[(cnd, m)] = dict(
                n=len(M), completed=int(g("completed").sum()), dep_runs=int(sum(p != "none" for p in ph)),
                ph_before=ph.count("before exclusion"), ph_while=ph.count("while excluded"), ph_after=ph.count("after readmission"),
                max_ct=float(g("max_ct").mean()), max_ct_max=float(g("max_ct").max()), dep_time=B.nanmean(g("dep_time")),
                t_stop=B.nanmean(g("t_stop")), t_slow=B.nanmean(g("t_slow")), t_complete=B.nanmean(g("t_complete")),
                t_complete_sd=B.nansd(g("t_complete")), n_readmit=float(g("n_readmit").mean()), n_prem=float(g("n_premature").mean()),
                t_readmit=B.nanmean(g("t_readmit")), t_full=B.nanmean(g("t_full_speed")), t_restart=B.nanmean(g("t_restart_from_stop")),
                n_restart=int(np.sum(~np.isnan(g("t_restart_from_stop")))), first_dep=B.nanmean(g("first_dep")))
    base = agg[("C0_fault_free", "consec")]["t_complete"]
    keys = list(rows[0].keys())
    with open(os.path.join(RES, "per_run_metrics_v2.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    hdr = ["condition", "rule", "runs reaching end [of 20]", "runs with corridor departure", "first departure: before GNSS exclusion",
           "first departure: while GNSS excluded", "first departure: after GNSS readmitted", "mean first-departure time [s]",
           "max cross-track mean (max) [m]", "departure time [s]", "stopped [s]", "reduced speed [s]", "completion time [s]", "delay [s]",
           "GNSS readmission time, last [s]", "motion back to nominal speed [s]", "restart from stop [s] (n runs that stopped)",
           "premature readmissions / run"]
    L = []
    for cnd in ["C0_fault_free"] + B.COND_ORDER:
        for m in B.METHODS:
            r = agg[(cnd, m)]
            f1 = lambda x: "-" if math.isnan(x) else f"{x:.1f}"
            L.append([cnd, B.METHOD_LABEL[m], str(r["completed"]), str(r["dep_runs"]), str(r["ph_before"]), str(r["ph_while"]), str(r["ph_after"]),
                      f1(r["first_dep"]), f"{r['max_ct']:.2f} ({r['max_ct_max']:.2f})", f1(r["dep_time"]), f1(r["t_stop"]), f1(r["t_slow"]),
                      f"{r['t_complete']:.1f} ± {r['t_complete_sd']:.1f}", f"{r['t_complete'] - base:+.1f}", f1(r["t_readmit"]), f1(r["t_full"]),
                      f"{f1(r['t_restart'])} (n={r['n_restart']})", f"{r['n_prem']:.2f}"])
    with open(os.path.join(RES, "results_table_v2.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(hdr); w.writerows(L)
    with open(os.path.join(RES, "results_table_v2.md"), "w") as f:
        f.write(f"Run accounting: 5 conditions x 3 rules x 20 seeds = 300 runs = 240 fault runs (4 faults) + 60 fault-free runs "
                f"(the 3 rules cannot differ without a fault, so the 60 are 20 distinct runs repeated 3 times). Fault-free reference completion time {base:.1f} s.\n\n"
                "'Reaching end' = the rover stopped by its own estimate near the route end AND its TRUE position is within 1 m of the final waypoint. "
                "It says nothing about safety: see the departure columns.\n\n")
        f.write("| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr) + "\n")
        for l in L:
            f.write("| " + " | ".join(l) + " |\n")
    print("table written", f"{time.time() - t0:.0f}s")


# ---------------- coverage ------------------------------------------------------
def d2_of(log, alpha=1.0, beta=0.0, gamma=0.0):
    P00, P01, P11 = log[:, C["P00"]] * alpha, log[:, C["P01"]] * alpha, log[:, C["P11"]] * alpha
    ts = log[:, C["tsince"]]
    add = beta ** 2 + (gamma * ts) ** 2
    a, b, d = P00 + add, P01, P11 + add
    det = a * d - b * b
    dx, dy = log[:, C["dx"]], log[:, C["dy"]]
    return (d * dx * dx - 2 * b * dx * dy + a * dy * dy) / det, np.sqrt(det)


def _dev(args):
    s, cnd = args
    o = run_full(s, B.FAULTS[cnd], "consec")
    return (s, cnd), (o["log"].astype(np.float32), o["events"], o["metrics"])


def cmd_coverage():
    t0 = time.time()
    dev_path = os.path.join(CACHE, "runs_dev.pkl")
    if os.path.exists(dev_path):
        dev = pickle.load(open(dev_path, "rb"))
    else:
        dev = {}
        for s in range(100, 120):
            for cnd in ["C0_fault_free"] + B.COND_ORDER:
                k, v = _dev((s, cnd)); dev[k] = v
            print("dev seed", s, f"{time.time() - t0:.0f}s", flush=True)
        pickle.dump(dev, open(dev_path, "wb"))
    test = pickle.load(open(os.path.join(CACHE, "runs_test.pkl"), "rb"))
    # --- tuning on DEVELOPMENT seeds, conditions without an undetected GNSS bias (C0, C1, C3, C4) ---
    tune_conds = ["C0_fault_free", "C1_outage", "C3_slip_then_gnss", "C4_brief_recovery"]
    L = [dev[k][0] for k in dev if k[1] in tune_conds]
    L = np.vstack([lg[lg[:, 0] >= 1.5] for lg in L]).astype(float)
    best = None; grid = []
    for alpha in [1, 2, 4, 8, 16]:
        for beta in [0, 0.2, 0.3, 0.4, 0.5, 0.6]:
            for gamma in [0, 0.02, 0.04, 0.06, 0.08, 0.1]:
                d2, area = d2_of(L, alpha, beta, gamma)
                cov = float(np.mean(d2 <= CHI2_95)); ar = float(np.mean(area))
                grid.append((alpha, beta, gamma, cov, ar))
                if cov >= 0.95 and (best is None or ar < best[4]):
                    best = (alpha, beta, gamma, cov, ar)
    base_cov = float(np.mean(d2_of(L)[0] <= CHI2_95))
    print("DEV (tuning) coverage of untuned filter ellipse:", round(base_cov, 3))
    print("chosen (alpha, beta, gamma, dev coverage, mean sqrt(det)):", best)
    al, be, ga = best[:3]
    json.dump(dict(alpha=al, beta=be, gamma=ga, dev_coverage=best[3], dev_baseline_coverage=base_cov,
                   dev_seeds="100-119", tuned_on=tune_conds, nominal=0.95), open(os.path.join(RES, "uncertainty_model_tuned.json"), "w"), indent=2)
    # --- report on TEST seeds 0-19 (never used for tuning) ---
    def phase_masks(lg):
        st, fl = lg[:, C["state"]], lg[:, C["fault"]]
        return {"all": np.ones(len(lg), bool),
                "GNSS fused, no GNSS fault active": (st != 2) & (fl == 0),
                "GNSS excluded": st == 2,
                "GNSS fused while a GNSS fault is active (undetected)": (st != 2) & (fl == 1)}
    rows = []
    for cnd in ["C0_fault_free"] + B.COND_ORDER:
        acc = {}
        for s in range(20):
            lg = test[(s, cnd, "consec")][0].astype(float); lg = lg[lg[:, 0] >= 1.5]
            d2u, _ = d2_of(lg); d2t, _ = d2_of(lg, al, be, ga)
            for ph, mk in phase_masks(lg).items():
                a = acc.setdefault(ph, [0, 0, 0]); a[0] += int(mk.sum()); a[1] += int((d2u[mk] <= CHI2_95).sum()); a[2] += int((d2t[mk] <= CHI2_95).sum())
        for ph, (n, cu, ct) in acc.items():
            if n:
                rows.append([cnd, ph, n, round(cu / n, 3), round(ct / n, 3)])
    with open(os.path.join(RES, "coverage_95_ellipse.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["condition", "phase", "samples (0.1 s)", "coverage_untuned", "coverage_tuned"]); w.writerows(rows)
    with open(os.path.join(RES, "coverage_95_ellipse.md"), "w") as f:
        f.write(f"Nominal coverage 95 %. Tuned model: Sigma = {al} * P_pos + ({be} m)^2 I + ({ga} m/s * time since GNSS exclusion)^2 I. "
                f"Chosen on DEVELOPMENT seeds 100-119 (conditions C0, C1, C3, C4; smallest mean ellipse area with coverage >= 95 %; dev coverage {best[3]:.3f}, "
                f"untuned {base_cov:.3f}). Reported here on TEST seeds 0-19, never used for tuning. Rule R2 runs.\n\n")
        f.write("| condition | phase | samples | coverage, filter's own ellipse | coverage, tuned model |\n|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r[0]} | {r[1]} | {r[2]} | {100 * r[3]:.1f} % | {100 * r[4]:.1f} % |\n")
    print("coverage written", f"{time.time() - t0:.0f}s")


# ---------------- branching experiment ----------------------------------------
T_POL, HORIZON = 10.0, 45.0
LABEL = {'straight': 'St', 'far_turn': 'Far', 'near_turn': 'Near'}
SCEN_T0 = {"straight": 15.0, "far_turn": 40.0, "near_turn": 49.0}   # decision point: mid-straight / about 16 m / about 7 m before corner 1 (from `scan`)
LOCS = ["straight", "far_turn", "near_turn"]


def make_faults(loc, ret, wheel, t0=None):
    t0 = SCEN_T0[loc] if t0 is None else t0
    t1 = t0 + 12.0
    out = [(t0, t1)]
    if ret == "short":
        out.append((t1 + 8.0, t1 + 23.0))             # clean GNSS for 8 s, then another outage of 15 s
    slips = [dict(t0=t0, t1=t1 + 45.0, scale=1.3)] if wheel == "slip" else []   # slip continues 45 s after GNSS first returns
    return dict(outages=out, ramps=[], slips=slips)


def prefix_to_decision(seed, F, t1):
    """Run with the fixed-wait rule until the step BEFORE the first GNSS readmission after outage 1; return a clone of that state."""
    s = Sim(seed, F, "fixed")
    snap = None
    while True:
        if s.k % 100 == 99 and s.ekf is not None:
            snap = s.clone()
        n0 = len(s.trust.events) if s.trust is not None else 0
        more = s.step()
        if s.trust is not None and any(e[0] == "readmit" and e[1] >= t1 for e in s.trust.events[n0:]):
            return snap
        if not more:
            return None


def branch_metrics(sim, snap_k, pol):
    log = np.array(sim.rows); t_dec = sim.t_dec
    post = log[log[:, 0] >= snap_k * B.CFG["dt"]]
    ect = post[:, C["ect"]]
    dep = np.where(ect > B.CT_LIMIT)[0]
    ev = [e for e in sim.trust.events if e[1] >= snap_k * B.CFG["dt"]]
    return dict(depart=int(len(dep) > 0), first_dep=(float(post[dep[0], 0] - t_dec) if len(dep) and t_dec else float("nan")),
                max_ct=float(ect.max()), dep_time=float(0.1 * len(dep)), max_err=float(post[:, C["perr"]].max()),
                end_err=float(post[-1, C["perr"]]), progress=float(post[-1, C["s_true"]] - post[0, C["s_true"]]),
                re_excl=sum(1 for e in ev if e[0] == "exclude"), t_dec=t_dec,
                t_motion_restart=(t_dec + (T_POL if pol == "HOLD" else 0.0)) if t_dec is not None else float("nan"))


def _branch_job(args):
    loc, ret, wheel, seed, t0 = args
    F = make_faults(loc, ret, wheel, t0); t1 = t0 + 12.0
    snap = prefix_to_decision(seed, F, t1)
    if snap is None:
        return (loc, ret, wheel, seed), None
    pre = dict(ect=B.cross_track(snap.p), s_true=snap.s_true, err=float(np.hypot(*(snap.p - snap.ekf.x[:2]))), t=snap.k * snap.c["dt"],
               z_disagree=float(np.hypot(*(np.mean([f[1:] for f in snap.trust.fixes[-10:]], axis=0) - snap.ekf.x[:2]))),
               inside=bool(B.cross_track(snap.p) < B.CT_LIMIT), s_est=snap.s_prog)
    res = {}
    for pol in ["HOLD", "SLOW", "RESUME"]:
        b = snap.clone(); b.arm(pol, T_POL)
        kend = snap.k + int(HORIZON / snap.c["dt"])
        while b.k < kend and b.step():
            pass
        m = branch_metrics(b, snap.k, pol); m["rows"] = np.array(b.rows, np.float32); m["events"] = list(b.trust.events)
        res[pol] = m
    return (loc, ret, wheel, seed), dict(pre=pre, res=res, F=F)


def cmd_scan():
    for t0 in [30, 34, 38, 42, 46]:
        F = make_faults("turn", "lasting", "slip", t0)
        snap = prefix_to_decision(0, F, t0 + 12.0)
        print(t0, None if snap is None else (round(snap.k * 0.01, 1), round(snap.s_true, 1), round(snap.s_prog, 1), round(B.cross_track(snap.p), 2)))


def cmd_branch(n_seeds=20):
    t0 = time.time()
    out = {}
    for loc in LOCS:
        for ret in ["lasting", "short"]:
            for wheel in ["none", "slip"]:
                for s in range(n_seeds):
                    k, v = _branch_job((loc, ret, wheel, s, SCEN_T0[loc])); out[k] = v
                print(loc, ret, wheel, f"{time.time() - t0:.0f}s", flush=True)
    pickle.dump(out, open(os.path.join(CACHE, "branch.pkl"), "wb"))
    write_branch(out)


def write_branch(out):
    rows = []
    hdr = ["location", "GNSS return", "wheel fault", "policy", "valid seeds", "disagreement GNSS-vs-estimate at decision [m] (mean)",
           "true est. error at decision [m]", "departures [runs]", "max cross-track mean (max) [m]", "progress in 45 s [m]",
           "progress lost vs RESUME [m]", "max est. error [m]", "GNSS re-exclusions / run"]
    md = []
    for loc in LOCS:
        for ret in ["lasting", "short"]:
            for wheel in ["none", "slip"]:
                S = [(s, out[(loc, ret, wheel, s)]) for s in range(20) if out.get((loc, ret, wheel, s)) is not None and out[(loc, ret, wheel, s)]["pre"]["inside"]]
                if not S:
                    continue
                dis = np.mean([v["pre"]["z_disagree"] for _, v in S]); er = np.mean([v["pre"]["err"] for _, v in S])
                prog_res = np.array([v["res"]["RESUME"]["progress"] for _, v in S])
                for pol in ["HOLD", "SLOW", "RESUME"]:
                    M = [v["res"][pol] for _, v in S]
                    prog = np.array([m["progress"] for m in M]); mct = np.array([m["max_ct"] for m in M])
                    rows.append([loc, ret, wheel, pol, str(len(S)), f"{dis:.2f}", f"{er:.2f}", f"{int(sum(m['depart'] for m in M))}/{len(S)}",
                                 f"{mct.mean():.2f} ({mct.max():.2f})", f"{prog.mean():.1f}", f"{(prog_res - prog).mean():.1f}",
                                 f"{np.mean([m['max_err'] for m in M]):.2f}", f"{np.mean([m['re_excl'] for m in M]):.2f}"])
    with open(os.path.join(RES, "branch_results.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(hdr); w.writerows(rows)
    with open(os.path.join(RES, "branch_results.md"), "w") as f:
        f.write(f"Branching experiment. Each seed: the fixed-wait rule runs until one step before its first GNSS readmission after outage 1 (rover inside the corridor, "
                f"state saved). From that identical state three branches run for {HORIZON:.0f} s: HOLD (speed 0 for {T_POL:.0f} s after readmission), SLOW (0.4 m/s cap for "
                f"{T_POL:.0f} s) or RESUME (normal speed immediately); afterwards all three use the normal supervisor. GNSS readmission, reset and update rule are identical in all branches.\n\n")
        f.write("| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr) + "\n")
        for r in rows:
            f.write("| " + " | ".join(r) + " |\n")
    plot_branch(out)
    print("branch results written")


def plot_branch(out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    # ---------- Figure A: one annotated case (turn, slip continues, short return) ----------
    key = ("near_turn", "short", "slip")
    seeds = [s for s in range(20) if out.get(key + (s,)) and out[key + (s,)]["pre"]["inside"]]
    mx = np.array([out[key + (s,)]["res"]["RESUME"]["max_ct"] for s in seeds]); s0 = seeds[int(np.argsort(mx)[len(mx) // 2])]
    o = out[key + (s0,)]; F = o["F"]
    col = {"HOLD": "#d97706", "SLOW": "#2563eb", "RESUME": "#059669"}
    fig, axs = plt.subplots(2, 2, figsize=(15, 10))
    ax = axs[0, 0]; B.draw_corridor(ax)
    for pol, m in o["res"].items():
        r = m["rows"]; ax.plot(r[:, C["px"]], r[:, C["py"]], color=col[pol], lw=1.8, label=f"true path, {pol}")
    r = o["res"]["RESUME"]["rows"]; td = o["res"]["RESUME"]["t_dec"]; i = int(np.argmin(abs(r[:, 0] - td)))
    ax.plot(r[i, C["px"]], r[i, C["py"]], "k*", ms=15, zorder=6)
    ax.annotate(f"restart decision, t = {td:.1f} s\nGNSS readmitted; rover inside corridor\nGNSS vs estimate disagree by {o['pre']['z_disagree']:.2f} m",
                (r[i, C["px"]], r[i, C["py"]]), (r[i, C["px"]] - 17, r[i, C["py"]] + 7.5), arrowprops=dict(arrowstyle="->"), fontsize=8, bbox=dict(fc="w", ec="gray"))
    ax.annotate("corner 1 (turn zone starts 3 m before)", (60, 0), (41, -3.6), arrowprops=dict(arrowstyle="->"), fontsize=8)
    ax.set_xlim(36, 66); ax.set_ylim(-5, 22); ax.set_aspect("equal", adjustable="box"); ax.legend(fontsize=8, loc="upper left"); ax.grid(alpha=0.3)
    ax.set_title(f"True paths from the same saved state (seed {s0}; about 7 m before corner 1; wheel slip continues; short GNSS return)", fontsize=9)
    panels = [(axs[0, 1], "ect", "true cross-track [m]"), (axs[1, 0], "perr", "position error |estimate - true| [m]  (dashed: filter's own 95 % radius)"),
              (axs[1, 1], "vcmd", "commanded speed [m/s]")]
    for a, cn, lab in panels:
        for pol, m in o["res"].items():
            r = m["rows"]; a.plot(r[:, 0], r[:, C[cn]], color=col[pol], label=pol, lw=1.5)
            if cn == "perr":
                a.plot(r[:, 0], np.sqrt(CHI2_95 * 0.5 * (r[:, C["P00"]] + r[:, C["P11"]])), color=col[pol], ls="--", lw=0.9)
        for t0_, t1_ in F["outages"]:
            a.axvspan(t0_, t1_, color="#e53e3e", alpha=0.10)
        for sl in F["slips"]:
            a.axvspan(sl["t0"], sl["t1"], color="#ed8936", alpha=0.07)
        a.axvline(td, color="k", lw=1.3); a.axvline(td + T_POL, color="gray", ls=":")
        a.set_ylabel(lab, fontsize=8); a.set_xlim(td - 14, td + 45); a.set_xlabel("time [s]   (red = GNSS outage, orange = wheel slip)", fontsize=8); a.grid(alpha=0.3)
        yl = a.get_ylim(); a.text(td + 0.4, yl[1] - 0.04 * (yl[1] - yl[0]), "GNSS readmitted = restart decision", fontsize=7, va="top")
        a.text(td + T_POL + 0.4, yl[0] + 0.04 * (yl[1] - yl[0]), "end of HOLD / SLOW window", fontsize=7)
        if cn == "ect":
            a.axhline(B.CT_LIMIT, color="#c05621", ls=":"); a.text(td + 20, B.CT_LIMIT + 0.03, "corridor limit 1.625 m", fontsize=7, color="#c05621")
        if cn == "vcmd":
            a.text(td - 13.5, 0.55, "motion restart: SLOW and RESUME at the decision,\nHOLD 10 s later", fontsize=7, bbox=dict(fc="w", ec="none", alpha=0.8))
    panels[0][0].legend(fontsize=8, loc="center left")
    fig.tight_layout(); fig.savefig(os.path.join(PLOTS, "08_branch_annotated_case.png"), dpi=140); plt.close(fig)
    # ---------- Figure B: all 8 scenarios, three policies ----------
    scen = [(l, r_, w) for l in LOCS for r_ in ["lasting", "short"] for w in ["none", "slip"]]
    fig, ax = plt.subplots(1, 3, figsize=(19, 5)); w = 0.26; NS = len(scen)
    for j, (lab, fn) in enumerate([("max cross-track [m] (mean)", lambda M: np.mean([m["max_ct"] for m in M])),
                                   ("runs with corridor departure [% of 20 seeds]", lambda M: np.mean([m["depart"] for m in M]) * 100),
                                   ("progress lost vs RESUME in 45 s [m]", None)]):
        for i, pol in enumerate(["HOLD", "SLOW", "RESUME"]):
            vals = []
            for sc in scen:
                S = [out[sc + (s,)] for s in range(20) if out.get(sc + (s,)) and out[sc + (s,)]["pre"]["inside"]]
                if not S:
                    vals.append(0); continue
                if fn is None:
                    vals.append(np.mean([v["res"]["RESUME"]["progress"] - v["res"][pol]["progress"] for v in S]))
                else:
                    vals.append(fn([v["res"][pol] for v in S]))
            ax[j].bar(np.arange(NS) + (i - 1) * w, vals, w, color=col[pol], label=pol)
        ax[j].set_xticks(range(NS)); ax[j].set_xticklabels([f"{LABEL[s[0]]}\n{'L' if s[1] == 'lasting' else 'S'}\n{'slip' if s[2] == 'slip' else '-'}" for s in scen], fontsize=8)
        ax[j].set_title(lab, fontsize=9); ax[j].grid(alpha=0.3, axis="y")
    ax[0].axhline(B.CT_LIMIT, color="#c05621", ls=":"); ax[0].legend(fontsize=8)
    fig.suptitle("Restart decision from the same saved state. St = mid-straight, Far = about 16 m before corner 1, Near = about 7 m before corner 1; L = lasting GNSS return, S = short return then another outage; slip = wheel slip continues after GNSS returns", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(PLOTS, "09_branch_all_scenarios.png"), dpi=140); plt.close(fig)


def cmd_branchwrite():
    write_branch(pickle.load(open(os.path.join(CACHE, "branch.pkl"), "rb")))


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"regress": cmd_regress, "table": cmd_table, "coverage": cmd_coverage, "scan": cmd_scan,
     "branch": cmd_branch, "branchwrite": cmd_branchwrite}[cmd]()