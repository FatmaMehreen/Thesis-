#!/usr/bin/env python3
"""
verify_m3dgr.py - one-shot verification of sensor and reference-trajectory availability
for ONE M3DGR outdoor sequence (written for Grass01).

Usage (PowerShell, from your thesis folder):
    py -3.13 verify_m3dgr.py Grass01.bag Grass01_fixed.txt
    py -3.13 verify_m3dgr.py Grass01.bag Grass01_fixed.txt --out verify_out

Needs: numpy, matplotlib, rosbags     (py -3.13 -m pip install numpy matplotlib rosbags)

It replaces your separate inspect_*.py / check_*.py scripts and adds the checks that were still missing:
  A  sensors present, rates, unique timestamps, gaps            (you had this)
  B  reference file: rate, coverage, duplicates, stationary / suspicious stretches   (you had this)
  C  which GNSS topic to use, and whether fix-status / covariance are usable
  D  GNSS (lat/lon) -> local ENU, rigid alignment to the reference, residual statistics
     + is the reference INDEPENDENT of the GNSS stream? (residual of a few cm = same source)
  E  wheel odometry vs reference (scale / drift) after alignment
  F  time offsets: odom vs reference, gyro vs odom yaw rate, GNSS vs reference
  G  IMU units and noise at standstill, and suggested simulator noise values
Writes: m3dgr_verification_report.md, m3dgr_verification.json, m3dgr_verification.png
"""
import argparse, json, math, os, sys
from pathlib import Path
import numpy as np

TOP_GNSS = {"receiver_lla": "/ublox_driver/receiver_lla", "mavros": "/mavros/global_position/raw/fix"}
TOP_ODOM = "/odom"
TOP_IMU = ["/camera/imu", "/livox/mid360/imu", "/livox/avia/imu"]
REPORT = []          # (check, result, status, note)


def add(check, result, status, note=""):
    REPORT.append((check, str(result), status, note))
    print(f"[{status:4s}] {check}: {result}" + (f"   <- {note}" if note else ""))


# ----------------------------------------------------------------------------- reading
def _t(h):
    st = h.stamp
    sec = getattr(st, "sec", getattr(st, "secs", 0))
    ns = getattr(st, "nanosec", getattr(st, "nsec", 0))
    return sec + ns * 1e-9


def read_bag(bag):
    """Reads a ROS 1 .bag with rosbags.rosbag1 only (no rosbag2/sqlite, so no apsw DLL is needed)."""
    from rosbags.rosbag1 import Reader
    try:                                            # rosbags >= 0.10
        from rosbags.typesys import Stores, get_typestore
        _ts = get_typestore(Stores.ROS1_NOETIC)
        deser = lambda raw, c: _ts.deserialize_ros1(raw, c.msgtype)
    except ImportError:                             # older rosbags
        from rosbags.serde import deserialize_ros1
        deser = lambda raw, c: deserialize_ros1(raw, c.msgtype)
    want = set(TOP_GNSS.values()) | {TOP_ODOM} | set(TOP_IMU)
    D = {k: [] for k in want}
    with Reader(Path(bag)) as r:
        conns = [c for c in r.connections if c.topic in want]
        have = {c.topic for c in conns}
        for miss in sorted(want - have):
            add(f"topic {miss}", "NOT IN BAG", "FAIL")
        for c, ts, raw in r.messages(connections=conns):
            m = deser(raw, c)
            tb = ts * 1e-9
            if c.topic in TOP_GNSS.values():
                cov = list(m.position_covariance)
                D[c.topic].append((tb, _t(m.header), m.latitude, m.longitude, m.altitude, m.status.status, cov[0], cov[4]))
            elif c.topic == TOP_ODOM:
                q = m.pose.pose.orientation
                yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
                D[c.topic].append((tb, _t(m.header), m.pose.pose.position.x, m.pose.pose.position.y, yaw,
                                   m.twist.twist.linear.x, m.twist.twist.angular.z, m.pose.covariance[0], m.pose.covariance[35]))
            else:
                a_, g_ = m.linear_acceleration, m.angular_velocity
                D[c.topic].append((tb, _t(m.header), a_.x, a_.y, a_.z, g_.x, g_.y, g_.z))
    return {k: np.array(v, float) for k, v in D.items()}


def load_ref(path):
    A = np.loadtxt(path, comments="#")
    raw_rows = len(A)
    keep = np.concatenate([[True], np.diff(A[:, 0]) > 0.020])
    return A, A[keep], raw_rows


# ----------------------------------------------------------------------------- maths helpers
def lla_to_enu(lat, lon, alt, lat0, lon0, alt0):
    a, f = 6378137.0, 1 / 298.257223563
    e2 = f * (2 - f)

    def ecef(la, lo, h):
        la, lo = np.radians(la), np.radians(lo)
        N = a / np.sqrt(1 - e2 * np.sin(la) ** 2)
        return np.array([(N + h) * np.cos(la) * np.cos(lo), (N + h) * np.cos(la) * np.sin(lo), (N * (1 - e2) + h) * np.sin(la)])
    d = ecef(lat, lon, alt) - ecef(lat0, lon0, alt0)[:, None] if np.ndim(lat) else ecef(lat, lon, alt) - ecef(lat0, lon0, alt0)
    la0, lo0 = math.radians(lat0), math.radians(lon0)
    Rm = np.array([[-math.sin(lo0), math.cos(lo0), 0],
                   [-math.sin(la0) * math.cos(lo0), -math.sin(la0) * math.sin(lo0), math.cos(la0)],
                   [math.cos(la0) * math.cos(lo0), math.cos(la0) * math.sin(lo0), math.sin(la0)]])
    return (Rm @ d).T


def umeyama(src, dst, with_scale=False):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    S, Dd = src - mu_s, dst - mu_d
    U, sig, Vt = np.linalg.svd(Dd.T @ S / len(src))
    d = np.sign(np.linalg.det(U @ Vt))
    Dm = np.diag([1, d])
    R = U @ Dm @ Vt
    s = (sig * np.diag(Dm)).sum() / (S ** 2).sum() * len(src) if with_scale else 1.0
    t = mu_d - s * R @ mu_s
    return R, t, s


def apply(R, t, s, X):
    return (s * (R @ X.T)).T + t


def stats(e):
    e = np.asarray(e)
    return dict(median=float(np.median(e)), rms=float(np.sqrt(np.mean(e ** 2))), p95=float(np.percentile(e, 95)), max=float(e.max()))


def interp_xy(t_src, xy, t_q):
    return np.c_[np.interp(t_q, t_src, xy[:, 0]), np.interp(t_q, t_src, xy[:, 1])]


def best_lag(ta, a, tb, b, max_lag=3.0, step=0.05):
    """lag L such that a(t) ~ b(t+L)  (positive L: b is delayed relative to a)."""
    t = np.arange(max(ta[0], tb[0]) + max_lag, min(ta[-1], tb[-1]) - max_lag, step)
    A = np.interp(t, ta, a); A = (A - A.mean()) / (A.std() + 1e-12)
    best = (0, -2)
    for L in np.arange(-max_lag, max_lag + 1e-9, step):
        B = np.interp(t + L, tb, b); B = (B - B.mean()) / (B.std() + 1e-12)
        c = float(np.mean(A * B))
        if c > best[1]:
            best = (float(L), c)
    return best


def rate_info(t):
    t = np.asarray(t)
    u = np.unique(t)
    dt = np.diff(u)
    return dict(n=len(t), n_unique=len(u), dup_frac=1 - len(u) / max(len(t), 1), dur=float(u[-1] - u[0]),
                rate=float((len(u) - 1) / (u[-1] - u[0])) if len(u) > 1 else float("nan"),
                med_dt=float(np.median(dt)) if len(dt) else float("nan"), max_gap=float(dt.max()) if len(dt) else float("nan"))


def stationary_intervals(t, speed, thr, min_len):
    out, start = [], None
    for i in range(len(t)):
        if speed[i] < thr:
            start = t[i] if start is None else start
        else:
            if start is not None and t[i - 1] - start >= min_len:
                out.append((start, t[i - 1]))
            start = None
    if start is not None and t[-1] - start >= min_len:
        out.append((start, t[-1]))
    return out


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bag"); ap.add_argument("ref"); ap.add_argument("--out", default=".")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    print("reading bag ...")
    D = read_bag(args.bag)
    Araw, A, raw_rows = load_ref(args.ref)
    J = {}

    # ---------------- A. sensor availability --------------------------------------------------
    print("\n=== A. sensor availability and timing (header stamps) ===")
    for name, top in TOP_GNSS.items():
        d = D[top]
        if len(d) == 0:
            continue
        ri = rate_info(d[:, 1]); J["gnss_" + name] = ri
        ok = ri["dup_frac"] < 0.05 and ri["rate"] > 4
        add(f"GNSS {name} ({top})", f"{ri['n']} msgs, {ri['n_unique']} unique stamps, {ri['rate']:.1f} Hz unique, max gap {ri['max_gap']:.2f} s, repeated stamps {100 * ri['dup_frac']:.0f} %",
            "PASS" if ok else "WARN", "" if ok else "repeated header stamps: use unique stamps only (the stream is NOT really that fast)")
    od = D[TOP_ODOM]
    if len(od):
        ri = rate_info(od[:, 1]); J["odom"] = ri
        add("wheel odometry (/odom)", f"{ri['n']} msgs, {ri['rate']:.1f} Hz, max gap {ri['max_gap']:.3f} s", "PASS" if ri["max_gap"] < 3 * ri["med_dt"] else "WARN")
    for top in TOP_IMU:
        d = D[top]
        if len(d) == 0:
            continue
        ri = rate_info(d[:, 1]); J["imu_" + top] = ri
        ok = ri["dup_frac"] < 0.05 and ri["max_gap"] < 5 * ri["med_dt"] + 1e-9
        add(f"IMU {top}", f"{ri['rate']:.1f} Hz, repeated stamps {100 * ri['dup_frac']:.0f} %, max gap {ri['max_gap']:.3f} s",
            "PASS" if ok else "WARN", "" if ok else "irregular/duplicated stamps - do not use for the simulator noise model")

    # ---------------- B. reference trajectory -----------------------------------------------
    print("\n=== B. reference trajectory ===")
    tr, xr = A[:, 0], A[:, 1:3]
    ri = rate_info(tr); J["reference"] = ri
    sp = np.hypot(*np.diff(xr, axis=0).T) / np.maximum(np.diff(tr), 1e-6)
    path = float(np.sum(np.hypot(*np.diff(xr, axis=0).T)))
    add("reference rows", f"{raw_rows} raw, {len(A)} after dropping rows <20 ms apart ({raw_rows - len(A)} dropped), {ri['rate']:.1f} Hz", "PASS" if A.shape[1] >= 4 else "FAIL",
        f"columns={Araw.shape[1]} (expected 8: t x y z qx qy qz qw)")
    ident = bool(np.allclose(Araw[:, 4:7], 0) and np.allclose(Araw[:, 7], 1)) if Araw.shape[1] >= 8 else False
    add("reference orientation", "always identity" if ident else "has orientation", "WARN" if ident else "PASS",
        "position only: no heading ground truth. Heading can only be derived from the direction of travel." if ident else "")
    add("reference path", f"length {path:.1f} m, mean speed {path / (tr[-1] - tr[0]):.2f} m/s, z range {A[:, 3].min():.2f}..{A[:, 3].max():.2f} m", "INFO")
    for nm_, top_ in TOP_GNSS.items():
        g_ = D[top_]
        if len(g_) == 0:
            continue
        gu_ = g_[np.unique(g_[:, 1], return_index=True)[1]]
        cov_ = (min(tr[-1], gu_[-1, 1]) - max(tr[0], gu_[0, 1])) / (gu_[-1, 1] - gu_[0, 1])
        add(f"reference covers {nm_} time span", f"{100 * cov_:.1f} %  (GNSS stamps {gu_[0, 1] - tr[0]:+.1f}..{gu_[-1, 1] - tr[0]:+.1f} s relative to reference start)",
            "PASS" if cov_ > 0.98 else "FAIL", "" if cov_ > 0.98 else "header stamps do not line up with the reference time base: check for a constant offset (e.g. 18 s GPS-UTC)")
    g = D[TOP_GNSS["mavros"]] if len(D[TOP_GNSS["mavros"]]) else D[TOP_GNSS["receiver_lla"]]
    sp_s = np.convolve(sp, np.ones(7) / 7, mode="same")
    still = stationary_intervals(tr[1:], sp_s, 0.12, 3.0)
    add("stationary intervals in reference", ", ".join(f"{a - tr[0]:.1f}-{b - tr[0]:.1f}s" for a, b in still) or "none", "INFO",
        "usable for IMU / wheel noise at standstill")
    # suspicious straight stretches: reference perfectly straight for >=10 s while the robot clearly turned (odom yaw) ---
    sus = []
    for t0 in np.arange(tr[0], tr[-1] - 10, 2.0):
        sel = (tr >= t0) & (tr <= t0 + 10)
        if sel.sum() < 20 or np.ptp(xr[sel, 0]) + np.ptp(xr[sel, 1]) < 3:
            continue
        P = xr[sel] - xr[sel].mean(0)
        dev = np.abs(P @ np.linalg.svd(P, full_matrices=False)[2][1]).max()
        so = (od[:, 1] >= t0) & (od[:, 1] <= t0 + 10)
        yaw_change = float(np.ptp(np.unwrap(od[so, 4]))) if so.sum() > 10 else 0
        if dev < 0.05 and yaw_change > 0.35:
            sus.append((t0 - tr[0], yaw_change))
    if sus:
        add("reference straighter than the robot's motion", "; ".join(f"{a:.0f}-{a + 10:.0f}s (odom yaw changes {math.degrees(b):.0f} deg)" for a, b in sus[:4]), "WARN",
            "reference is probably interpolated across a gap: exclude this stretch from any error statistic")
    else:
        add("reference vs odom straightness", "no stretch where the reference is straight but the odometry turns", "PASS",
            "if your earlier script flagged a straight stretch, it is straight in the odometry too (e.g. a long straight path)")

    # ---------------- C. GNSS topic, status and covariance ------------------------------------
    print("\n=== C. GNSS topic choice / usable fields ===")
    for name, top in TOP_GNSS.items():
        d = D[top]
        if len(d) == 0:
            continue
        st = np.unique(d[:, 5]); cv = (d[:, 6].min(), np.median(d[:, 6]), d[:, 6].max())
        usable_cov = d[:, 6].max() > 0 and d[:, 6].min() != d[:, 6].max()
        add(f"{name}: status / covariance", f"status values {st.tolist()}, cov_xx min/med/max {cv[0]:.2f}/{cv[1]:.2f}/{cv[2]:.2f} m^2",
            "PASS" if usable_cov else "WARN", "covariance usable as measurement sigma" if usable_cov else "covariance is zero/constant: no integrity information, sigma must be ASSUMED")
    add("decision", "state which GNSS topic the simulator noise is calibrated on and why", "TODO",
        "receiver_lla = 10 Hz, unique stamps, but no covariance; mavros = ~5 Hz unique + covariance but duplicated stamps. Neither gives a usable fix-quality flag.")

    # ---------------- D. GNSS vs reference (alignment + independence) -------------------------
    print("\n=== D. GNSS vs reference after rigid alignment ===")
    fig_data = {}
    for name, top in TOP_GNSS.items():
        d = D[top]
        if len(d) == 0:
            continue
        du = d[np.unique(d[:, 1], return_index=True)[1]]
        enu = lla_to_enu(du[:, 2], du[:, 3], du[:, 4], du[0, 2], du[0, 3], du[0, 4])[:, :2]
        m = (du[:, 1] >= tr[0]) & (du[:, 1] <= tr[-1])
        ref_i = interp_xy(tr, xr, du[m, 1])
        R, t, s = umeyama(enu[m], ref_i)
        aligned = apply(R, t, 1.0, enu[m])
        err = np.hypot(*(aligned - ref_i).T)
        R2, t2, s2 = umeyama(enu[m], ref_i, with_scale=True)
        # time offset: shift reference time to minimise residual. Coarse search +-30 s (a GPS-UTC leap-second offset is 18 s), then fine.
        def resid(L):
            ri_ = interp_xy(tr, xr, du[m, 1] + L)
            Rl, tl, _ = umeyama(enu[m], ri_)
            return float(np.sqrt(np.mean(np.hypot(*(apply(Rl, tl, 1.0, enu[m]) - ri_).T) ** 2)))
        coarse = [(resid(L), L) for L in np.arange(-30, 30.01, 0.5)]
        Lc = min(coarse)[1]
        best = min((resid(L), L) for L in np.arange(Lc - 0.5, Lc + 0.501, 0.05))
        best = (best[1], best[0])
        if abs(best[0]) > 1.0:
            ri_ = interp_xy(tr, xr, du[m, 1] + best[0]); Rl, tl, _ = umeyama(enu[m], ri_)
            err_shift = np.hypot(*(apply(Rl, tl, 1.0, enu[m]) - ri_).T)
            add(f"GNSS {name}: time offset to reference", f"best shift {best[0]:+.2f} s -> RMS {best[1]:.2f} m (was {stats(err)['rms']:.2f} m at 0 s); after shift median {np.median(err_shift):.2f} m", "WARN",
                "header stamps of this topic are offset from the reference time base" + (" (about 18 s = GPS-UTC leap seconds)" if abs(abs(best[0]) - 18) < 1.0 else ""))
        stt = stats(err); J["gnss_vs_ref_" + name] = dict(stt, scale=float(s2), best_time_shift=best[0], rotation_deg=math.degrees(math.atan2(R[1, 0], R[0, 0])))
        verdict = "WARN" if stt["median"] < 0.25 and abs(best[0]) <= 1.0 else ("WARN" if abs(best[0]) > 1.0 else "PASS")
        add(f"GNSS {name} vs reference (rigid fit)", f"median {stt['median']:.2f} m, RMS {stt['rms']:.2f} m, 95 % {stt['p95']:.2f} m, max {stt['max']:.2f} m; fitted scale {s2:.3f}; best time shift {best[0]:+.2f} s",
            verdict, ("reference is almost the same as this GNSS stream (decimetre residual): treat it as truth for position, NOT as an independent check of this stream's errors" if abs(best[0]) <= 1.0 else "large residual caused by a time offset: see the time-offset line") if verdict == "WARN" else "metre-level residual: reference looks independent of this stream")
        fig_data[name] = (du[m, 1] - tr[0], err)

    # ---------------- E/F. odometry vs reference and time offsets -----------------------------
    print("\n=== E/F. wheel odometry vs reference, time offsets ===")
    if len(od):
        t_o, xy_o = od[:, 1], od[:, 2:4]
        path_o = float(np.sum(np.hypot(*np.diff(xy_o, axis=0).T)))
        ref_at = interp_xy(tr, xr, t_o)
        R, t, _ = umeyama(xy_o, ref_at)
        e = np.hypot(*(apply(R, t, 1.0, xy_o) - ref_at).T)
        J["odom_vs_ref"] = dict(path_odom=path_o, path_ref=path, ratio=path_o / path, **stats(e))
        add("odom path length vs reference", f"odom {path_o:.1f} m vs reference {path:.1f} m (ratio {path_o / path:.2f})", "PASS" if abs(path_o / path - 1) < 0.1 else "WARN",
            "" if abs(path_o / path - 1) < 0.1 else "scale mismatch or reference gaps: check slip / which segments the reference covers")
        add("odom vs reference after rigid fit", f"RMS {stats(e)['rms']:.2f} m, max {stats(e)['max']:.2f} m", "INFO", "this is real dead-reckoning drift of the rover: compare with the drift the simulator assumes")
        # windowed DR drift: fix ONE global rotation from the first 30 s, then compare 10 s displacements
        sel0 = t_o < t_o[0] + 30
        R0, _, _ = umeyama(xy_o[sel0], ref_at[sel0])
        errs, dists = [], []
        bad = [(a_ + tr[0], a_ + tr[0] + 10) for a_, _ in sus]
        for t0_ in np.arange(t_o[0], t_o[-1] - 10, 5.0):
            if any(b0 - 10 < t0_ < b1 for b0, b1 in bad):
                continue
            i0_, i1_ = np.searchsorted(t_o, t0_), np.searchsorted(t_o, t0_ + 10)
            do = (R0 @ (xy_o[i1_] - xy_o[i0_]))
            dr = ref_at[i1_] - ref_at[i0_]
            if np.hypot(*dr) > 3.0:
                errs.append(float(np.hypot(*(do - dr)))); dists.append(float(np.hypot(*dr)))
        if errs:
            e_ = np.array(errs); d_ = np.array(dists)
            J["odom_window_drift_10s"] = dict(median=float(np.median(e_)), p95=float(np.percentile(e_, 95)), rel_median=float(np.median(e_ / d_)), n=len(e_))
            add("odom dead-reckoning drift over 10 s windows", f"median {np.median(e_):.2f} m, 95 % {np.percentile(e_, 95):.2f} m ({100 * np.median(e_ / d_):.0f} % of distance), {len(e_)} windows",
                "INFO", "compare with the simulator: its 10 s DR error is about 0.1-0.3 m (1-3 % of distance)")
        # /odom frame/covariance
        add("odom covariance", f"pose cov xx = {np.unique(od[:, 7]).tolist()[:3]}, yaw = {np.unique(od[:, 8]).tolist()[:3]}", "WARN",
            "constant values: not a real uncertainty. /odom frame is odom_combined (robot_pose_ekf style): it may already be fused with an IMU. Treat as 'wheel+IMU odometry', not raw encoders.")
        # speed correlation odom vs reference
        sp_t = 0.5 * (tr[1:] + tr[:-1]); L, c = best_lag(sp_t, sp, t_o, od[:, 5], 3.0)
        add("time offset reference -> odom (speed correlation)", f"best lag {L:+.2f} s, correlation {c:.2f}", "PASS" if abs(L) < 0.3 and c > 0.5 else "WARN")
        J["lag_ref_odom"] = L
    # IMU vs odom yaw rate
    for top in TOP_IMU:
        d = D[top]
        if len(d) == 0 or len(od) == 0:
            continue
        ri = rate_info(d[:, 1])
        if ri["dup_frac"] > 0.05:
            add(f"IMU {top} vs odom", "skipped", "WARN", "duplicated stamps")
            continue
        anorm = np.median(np.linalg.norm(d[:, 2:5], axis=1))
        units = "m/s^2" if 8 < anorm < 11 else ("g" if 0.8 < anorm < 1.2 else "UNKNOWN")
        res = []
        for ax_i, nm in zip((5, 6, 7), "xyz"):
            L, c = best_lag(od[:, 1], od[:, 6], d[:, 1], d[:, ax_i], 1.0)
            res.append((abs(c), nm, L, ax_i, c))
        _, nm, L, ax_i, c = max(res)
        gain = float(np.polyfit(np.interp(d[:, 1], od[:, 1], od[:, 6]), d[:, ax_i], 1)[0]) if True else 0.0
        add(f"IMU {top}", f"accel norm {anorm:.2f} ({units}); gyro axis best matching odom yaw rate = {nm} (corr {c:+.2f}, lag {L:+.2f} s, gain {gain:+.2f})", "PASS" if abs(c) > 0.7 else "WARN",
            "gain should be about +1 (or -1 if the axis points down); |gain| < 1 means odom yaw rate and gyro disagree in scale" if abs(c) > 0.7 else "weak match: odom yaw rate may be fused/filtered or axes differ")
        J["imu_axis_" + top] = dict(units=units, axis=nm, corr=c, lag=L, gain=gain)

    # ---------------- G. standstill noise -> suggested simulator values ----------------------
    print("\n=== G. standstill statistics (use to justify simulator noise) ===")
    sug = {}
    if len(still):
        a, b = still[0]
        for top in TOP_IMU:
            d = D[top]
            if len(d) == 0 or rate_info(d[:, 1])["dup_frac"] > 0.05:
                continue
            s_ = (d[:, 1] >= a + 0.5) & (d[:, 1] <= b - 0.5)
            if s_.sum() > 50:
                gstd = d[s_, 5:8].std(0); gmean = d[s_, 5:8].mean(0)
                add(f"{top} at standstill ({b - a:.1f} s)", f"gyro mean {np.round(gmean, 4).tolist()} rad/s (bias), gyro std {np.round(gstd, 4).tolist()} rad/s per sample", "INFO")
                sug[top] = dict(gyro_bias=gmean.tolist(), gyro_std=gstd.tolist())
        so = (od[:, 1] >= a + 0.5) & (od[:, 1] <= b - 0.5)
        if so.sum() > 5:
            add("odom at standstill", f"speed std {od[so, 5].std():.4f} m/s, yaw-rate std {od[so, 6].std():.4f} rad/s", "INFO",
                "likely exactly 0: wheel noise only shows while moving, so the simulator's 0.03 m/s stays an ASSUMPTION")
    J["suggested_noise"] = sug
    J["simulator_values_to_compare"] = dict(gnss_sigma_per_axis=0.58, gyro_noise=0.01, gyro_bias=0.005, wheel_speed_noise=0.03)

    # ---------------- outputs ----------------------------------------------------------------
    n_fail = sum(1 for r in REPORT if r[2] == "FAIL"); n_warn = sum(1 for r in REPORT if r[2] == "WARN")
    with open(os.path.join(args.out, "m3dgr_verification_report.md"), "w", encoding="utf-8") as f:
        f.write(f"# M3DGR verification: {os.path.basename(args.bag)}\n\n{n_fail} FAIL, {n_warn} WARN\n\n| Check | Result | Status | Note |\n|---|---|---|---|\n")
        for c, r_, s_, n_ in REPORT:
            f.write(f"| {c} | {r_} | {s_} | {n_} |\n")
    with open(os.path.join(args.out, "m3dgr_verification.json"), "w") as f:
        json.dump(J, f, indent=2, default=float)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(17, 5))
        ax[0].plot(xr[:, 0], xr[:, 1], "k", label="reference")
        if len(od):
            ax[0].plot(*apply(R, t, 1.0, od[:, 2:4]).T, "r", lw=0.8, label="odom (rigidly aligned)")
        ax[0].set_aspect("equal"); ax[0].legend(); ax[0].set_title("reference vs odometry"); ax[0].grid(alpha=0.3)
        for nm, (tt, ee) in fig_data.items():
            ax[1].plot(tt, ee, label=f"GNSS {nm}")
        ax[1].set_title("GNSS horizontal residual to reference [m]"); ax[1].set_xlabel("t [s]"); ax[1].legend(); ax[1].grid(alpha=0.3)
        ax[2].plot(sp_t - tr[0], sp, label="reference speed"); ax[2].plot(od[:, 1] - tr[0], od[:, 5], lw=0.6, label="odom vx"); ax[2].legend(); ax[2].set_title("speeds"); ax[2].grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(os.path.join(args.out, "m3dgr_verification.png"), dpi=140)
    except Exception as ex:
        print("plot skipped:", ex)
    print(f"\nDONE: {n_fail} FAIL, {n_warn} WARN. Report: {os.path.join(args.out, 'm3dgr_verification_report.md')}")


if __name__ == "__main__":
    main()
