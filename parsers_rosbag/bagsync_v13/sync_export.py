#!/usr/bin/env python3
"""
sync_export.py - resample every topic onto the camera frame times and write one CSV.

Each CSV row is one camera frame:
    timestamp   absolute time of the frame (header.stamp), seconds with full ns precision
    t_s         seconds since the first camera frame (same axis as the viewer)
    frame_idx   index of the frame in the bag (0-based), to pair rows with images
    ...         one column per field, named <topic>.<field>

How each field is brought to the frame time ("mode"):
    exact     topic is stamped with the camera's own stamps (apriltag /detections, tag /tf):
              the value from that same frame, empty if the tag was not seen
    linear    linear interpolation between the samples either side (floats)
    slerp     quaternions - spherical interpolation, sign-continuous
    euler     roll/pitch/yaw recomputed from the interpolated quaternion
    angle_deg heading in degrees - interpolated across the 359->0 wrap
    previous  last value at or before the frame (ints, bools, strings, modes)
Values are left empty (NaN) instead of being invented when the frame falls
outside the topic's data, or inside a gap longer than GAP_FACTOR x the topic's
normal sample period.

Usage
    python sync_export.py BAG --info
    python sync_export.py BAG --start 3.5 --stop 21.0 --out run1.csv
    python sync_export.py BAG --topics imu/data rel_alt detections --out run1.csv
    python sync_export.py BAG --start 3.5 --stop 21 --export-images frames/
BAG is the bag folder (with metadata.yaml) or the .mcap inside it.
--start/--stop are seconds since the first camera frame (as shown in the viewer).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from bagcache import BagData, Series, bag_summary, load_bag, quat_groups, quat_to_euler_deg
from fcutime import fcu_text, fcu_time_series

GAP_FACTOR = 3.0

# Per-column overrides: (regex matched against '<topic short>.<column>', mode).
# First match wins.  Modes: exact, linear, slerp, angle_deg, previous, skip.
RULES: list[tuple[str, str]] = [
    (r"compass_hdg\.data$", "angle_deg"),
    (r"\.heading$|\.hdg$|heading\.heading_deg$", "angle_deg"),
]


@dataclass
class SyncResult:
    t: np.ndarray                    # int64 ns target times
    t0: int                          # ns of first camera frame (t_s origin)
    frame_idx: np.ndarray | None
    names: list[str] = field(default_factory=list)
    kinds: list[str] = field(default_factory=list)
    modes: list[str] = field(default_factory=list)
    values: list[np.ndarray] = field(default_factory=list)
    notes: dict = field(default_factory=dict)

    @property
    def n_rows(self) -> int:
        return len(self.t)


# --------------------------------------------------------------------------- #
# Interpolation primitives (all vectorised)
# --------------------------------------------------------------------------- #
def _max_gap(ts: np.ndarray, gap_factor: float) -> float:
    if len(ts) < 2:
        return np.inf
    return max(gap_factor * float(np.median(np.diff(ts))), 1e6)


def _bracket(ts, tq, max_gap):
    """Left index, fraction and validity for linear interpolation."""
    n = len(ts)
    if n == 0:
        return np.zeros(len(tq), int), np.zeros(len(tq)), np.zeros(len(tq), bool)
    if n == 1:
        hit = tq == ts[0]
        return np.zeros(len(tq), int), np.zeros(len(tq)), hit
    k = np.searchsorted(ts, tq, side="right") - 1
    k0 = np.clip(k, 0, n - 2)
    t0, t1 = ts[k0], ts[k0 + 1]
    a = (tq - t0).astype(float) / (t1 - t0).astype(float)
    ok = (k >= 0) & (k <= n - 2) & ((t1 - t0) <= max_gap)
    ok |= (k >= 0) & (tq == ts[np.clip(k, 0, n - 1)])     # exact hit on a sample
    last = (k == n - 1) & (tq == ts[-1])
    a = np.where(last, 1.0, a)
    return k0, np.clip(a, 0.0, 1.0), ok


def interp_linear(ts, v, tq, max_gap):
    k0, a, ok = _bracket(ts, tq, max_gap)
    if len(ts) == 1:
        out = np.full(len(tq), np.nan)
        out[ok] = v[0]
        return out
    out = v[k0] + a * (v[k0 + 1] - v[k0])
    out[~ok] = np.nan
    return out


def interp_angle_deg(ts, v, tq, max_gap):
    good = ~np.isnan(v)
    if good.sum() == 0:
        return np.full(len(tq), np.nan)
    ts, v = ts[good], v[good]
    signed = np.nanmin(v) < 0
    un = np.degrees(np.unwrap(np.radians(v)))
    out = interp_linear(ts, un, tq, max_gap)
    return ((out + 180) % 360 - 180) if signed else (out % 360)


def interp_previous(ts, v, tq, max_hold):
    k = np.searchsorted(ts, tq, side="right") - 1
    ok = (k >= 0) & ((tq - ts[np.clip(k, 0, None)]) <= max_hold)
    kk = np.clip(k, 0, len(ts) - 1)
    if v.dtype.kind in "US":
        out = np.where(ok, v[kk], "").astype(object)
    else:
        out = np.where(ok, v[kk], np.nan)
    return out


def match_exact(ts, tq, tol):
    """Index into ts of the sample within tol of each target, or -1."""
    if len(ts) == 0:
        return np.full(len(tq), -1)
    i = np.clip(np.searchsorted(ts, tq), 0, len(ts) - 1)
    j = np.clip(i - 1, 0, len(ts) - 1)
    best = np.where(np.abs(ts[i] - tq) <= np.abs(ts[j] - tq), i, j)
    return np.where(np.abs(ts[best] - tq) <= tol, best, -1)


def take_exact(v, idx):
    if v.dtype.kind in "US":
        return np.where(idx >= 0, v[np.clip(idx, 0, None)], "").astype(object)
    return np.where(idx >= 0, v[np.clip(idx, 0, None)], np.nan)


def slerp_series(ts, q, tq, max_gap):
    """q: (n,4) xyzw. Returns (m,4) interpolated, NaN where invalid."""
    q = q.astype(float).copy()
    norm = np.linalg.norm(q, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        q = q / norm
    # make consecutive quaternions lie in the same hemisphere
    d = np.sum(q[1:] * q[:-1], axis=1)
    sgn = np.where(d < 0, -1.0, 1.0)
    q[1:] *= np.cumprod(sgn)[:, None]

    k0, a, ok = _bracket(ts, tq, max_gap)
    if len(ts) == 1:
        out = np.tile(q[0], (len(tq), 1))
        out[~ok] = np.nan
        return out
    q0, q1 = q[k0], q[k0 + 1]
    dot = np.clip(np.sum(q0 * q1, axis=1), -1.0, 1.0)
    theta = np.arccos(dot)
    s = np.sin(theta)
    small = s < 1e-6
    with np.errstate(invalid="ignore", divide="ignore"):
        w0 = np.where(small, 1 - a, np.sin((1 - a) * theta) / s)
        w1 = np.where(small, a, np.sin(a * theta) / s)
    out = w0[:, None] * q0 + w1[:, None] * q1
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    out[~ok] = np.nan
    return out


# --------------------------------------------------------------------------- #
# Mode selection
# --------------------------------------------------------------------------- #
def is_camera_locked(s: Series, frame_t: np.ndarray, tol_ns: int) -> bool:
    if len(frame_t) == 0 or len(s.t) == 0:
        return False
    idx = match_exact(frame_t, s.t, tol_ns)
    return float(np.mean(idx >= 0)) >= 0.9


def column_mode(s: Series, col: str, locked: bool, qprefixes: set) -> str:
    full = f"{s.short}.{col}"
    for pat, mode in RULES:
        if re.search(pat, full):
            return mode
    if locked:
        return "exact"
    if col in s.derived:
        return "euler"
    if "." in col and col.rsplit(".", 1)[0] in qprefixes and col[-1] in "xyzw":
        return "slerp"
    return "linear" if s.kinds.get(col) == "float" else "previous"


# --------------------------------------------------------------------------- #
# Main sync
# --------------------------------------------------------------------------- #
def target_times(data: BagData, start_s=None, stop_s=None, rate=None):
    """Frame times (or a fixed-rate grid) inside [start_s, stop_s] seconds since first frame."""
    if rate or data.n_frames == 0:
        rate = rate or 50.0
        lo = start_s if start_s is not None else 0.0
        if stop_s is None:
            ends = [s.t[-1] for s in data.series.values() if len(s.t)]
            stop_s = (max(ends) - data.t0) / 1e9 if ends else 0.0
        t = data.t0 + np.round(np.arange(lo, stop_s + 1e-9, 1.0 / rate) * 1e9).astype(np.int64)
        return t, None
    ft = data.frame_t
    m = np.ones(len(ft), bool)
    # start/stop are typed with 1 ms resolution: include a frame within half a millisecond
    if start_s is not None:
        m &= ft >= data.abs_ns(start_s) - 500_000
    if stop_s is not None:
        m &= ft <= data.abs_ns(stop_s) + 500_000
    idx = np.nonzero(m)[0]
    return ft[idx], idx


def sync(data: BagData, start_s=None, stop_s=None, columns=None,
         gap_factor: float = GAP_FACTOR, rate: float | None = None) -> SyncResult:
    """
    columns: None for everything, or an iterable of (series_name, column) pairs.
    """
    tq, fidx = target_times(data, start_s, stop_s, rate)
    res = SyncResult(t=tq, t0=data.t0, frame_idx=fidx)
    if len(tq) == 0:
        return res
    tol = int(max(1e6, 0.25 * data.frame_period_s * 1e9)) if data.n_frames > 1 else int(1e6)

    wanted: dict[str, list[str]] = {}
    if columns is None:
        for name, s in data.series.items():
            wanted[name] = [c for c in s.cols]
    else:
        for name, c in columns:
            if name in data.series and c in data.series[name].cols:
                wanted.setdefault(name, []).append(c)

    for name in sorted(wanted, key=_series_sort_key):
        s = data.series[name]
        locked = (rate is None and s.info.get("kind") not in ("derived", "tf_static")
                  and is_camera_locked(s, data.frame_t, tol))
        qpref = set(quat_groups(s.cols))
        gap = _max_gap(s.t, gap_factor)
        exact_idx = match_exact(s.t, tq, tol) if locked else None
        slerped: dict[str, np.ndarray] = {}
        res.notes[name] = {"time_source": s.time_source, "camera_locked": bool(locked),
                           "rate_hz": round(s.rate_hz, 3), "max_gap_ms": round(gap / 1e6, 2)
                           if np.isfinite(gap) else None}
        if s.info.get("kind") == "derived":
            res.notes[name].update(s.info)

        def quat_at(p):
            if p not in slerped:
                q = np.stack([s.cols[f"{p}.{a}"] for a in "xyzw"], axis=1)
                if locked:
                    out = np.full((len(tq), 4), np.nan)
                    ok = exact_idx >= 0
                    out[ok] = q[exact_idx[ok]]
                    slerped[p] = out
                else:
                    slerped[p] = slerp_series(s.t, q, tq, gap)
            return slerped[p]

        for col in wanted[name]:
            mode = column_mode(s, col, locked, qpref)
            if mode == "skip":
                continue
            v = s.cols[col]
            kind = s.kinds.get(col, "float")
            if col in s.derived:
                d = s.derived[col]
                q = quat_at(d["quat"])
                eul = dict(zip(("roll", "pitch", "yaw"), quat_to_euler_deg(*q.T)))
                out = eul[d["part"]]
                if d["part"] != "pitch":
                    # match the unwrapped native column (no +/-180 jumps)
                    okv = np.isfinite(v)
                    if okv.sum() >= 1:
                        ref = np.interp(tq.astype(float), s.t[okv].astype(float), v[okv])
                        fin = np.isfinite(out)
                        out = out.copy()
                        out[fin] -= 360.0 * np.round((out[fin] - ref[fin]) / 360.0)
                mode = "euler" if not locked else "exact"
            elif mode == "exact":
                out = take_exact(v, exact_idx)
            elif mode == "slerp":
                p, comp = col.rsplit(".", 1)
                out = quat_at(p)[:, "xyzw".index(comp)]
            elif mode == "angle_deg":
                out = interp_angle_deg(s.t, v, tq, gap)
            elif mode == "linear" and kind == "float":
                out = interp_linear(s.t, v, tq, gap)
            else:
                mode = "previous"
                out = interp_previous(s.t, v, tq, gap)
            res.names.append(f"{s.short}.{col}")
            res.kinds.append(kind)
            res.modes.append(mode)
            res.values.append(out)
    return res


# --------------------------------------------------------------------------- #
# IMU dead-reckoning over a window
# --------------------------------------------------------------------------- #
G = 9.80665
DERIVED_IMU = "/derived/imu_velocity"


def _find_series(data: BagData, want_cols, prefer=()):
    """A recorded series holding all of want_cols (calculated 'derived' series are never picked, so
    e.g. the gravity-removed IMU can't stand in for the recorded one)."""
    cands = [s for s in data.series.values() if s.msgtype != "derived" and all(c in s.cols for c in want_cols)]
    for p in prefer:
        for s in cands:
            if s.name.endswith(p):
                return s
    return cands[0] if cands else None


def _rotate(q, v):
    """Rotate vectors v (n,3) by unit quaternions q (n,4 xyzw)."""
    qv, w = q[:, :3], q[:, 3:4]
    t = 2.0 * np.cross(qv, v)
    return v + w * t + np.cross(qv, t)


# --------------------------------------------------------------------------- #
# Forward-motion diagnostic: the four horizontal thrusters (rc/out channels 0-3)
# --------------------------------------------------------------------------- #
HORIZONTAL_CHANNELS = (0, 1, 2, 3)   # rc/out: the horizontal (forward-moving) thrusters
DERIVED_THR = "/derived/forward_motion_diag"
IDLE_US = 25                         # |pwm - 1500| at or below this counts as idle


def thruster_series(data: BagData, channels=HORIZONTAL_CHANNELS) -> Series | None:
    """
    Forward-motion diagnostic, on rc/out's own times: for each horizontal thruster channel
      ch<N>_us   rc/out channels[N] - 1500 (µs). 0 = idle, the sign gives the direction.
    Outputs reading 0 (unused) or outside 800..2200 are treated as idle (1500).
    """
    rc = _find_series(data, ["channels[0]"], prefer=("rc/out",))
    if rc is None or "rc/out" not in rc.name:
        return None
    use = [int(c) for c in channels if f"channels[{int(c)}]" in rc.cols]
    if not use:
        return None
    cols = {}
    for c in use:
        pwm = rc.cols[f"channels[{c}]"].astype(float)
        cols[f"ch{c}_us"] = np.where((pwm >= 800) & (pwm <= 2200), pwm, 1500.0) - 1500.0
    return Series(DERIVED_THR, "derived/forward_motion_diag", "derived", rc.t, cols,
                  {k: "float" for k in cols}, rc.time_source, {},
                  {"kind": "derived", "channels": use, "source": rc.name,
                   "label": "forward-motion diagnostic: horizontal thrusters, PWM - 1500"})


DERIVED_HDG = "/derived/heading"


def heading_series(data: BagData) -> Series | None:
    """
    One standard heading for the whole bag, from the IMU orientation (on the IMU's own times):
      heading_deg            compass convention: 0 = north, 90 = east, clockwise, 0..360
      heading_unwrapped_deg  the same, but continuous: crossing north goes 359 -> 361 instead of
                             359 -> 0, so it can be differenced, averaged or filtered safely
    (mavros' imu orientation is ENU: yaw 0 = east, counter-clockwise; heading = 90 - yaw.)
    """
    s_imu = _find_series(data, ["orientation.w", "orientation.z"], prefer=("/imu/data",))
    if s_imu is None:
        return None
    q = np.stack([s_imu.cols[f"orientation.{a}"] for a in "xyzw"], axis=1)
    good = np.isfinite(q).all(1) & (np.linalg.norm(np.nan_to_num(q), axis=1) > 0.5)
    if good.sum() < 2:
        return None
    t, q = s_imu.t[good], q[good] / np.linalg.norm(q[good], axis=1, keepdims=True)
    hdg = 90.0 - np.degrees(_yaw_enu(q))
    unwrapped = np.degrees(np.unwrap(np.radians(hdg)))
    unwrapped += 360.0 * np.round((hdg[0] % 360.0 - unwrapped[0]) / 360.0)   # start inside 0..360
    return Series(DERIVED_HDG, "derived/heading", "derived", t,
                  {"heading_deg": hdg % 360.0, "heading_unwrapped_deg": unwrapped},
                  {"heading_deg": "float", "heading_unwrapped_deg": "float"}, s_imu.time_source, {},
                  {"kind": "derived", "source": s_imu.name})


DERIVED_GRAV = "/derived/imu/data/gravity_removed"
# g used for gravity removal, m/s². None = measured from the recording: the median magnitude of the
# accelerometer over the whole bag (the ROV is mostly not accelerating, so this is g as THIS sensor
# reads it, scale error included). Set a number (e.g. 9.80665) to use a fixed value instead.
GRAVITY_MS2: float | None = None


def gravity_removed_series(data: BagData, g: float | None = GRAVITY_MS2) -> Series | None:
    """
    The IMU with gravity removed, on the IMU's own times (orientation and acceleration come from the
    same imu/data message, so no interpolation is involved):
      linear_acceleration.x/y/z        a = f - g * R^T [0, 0, 1]: the accelerometer f minus gravity
                                       as seen in the body frame, m/s². Body (IMU) axes, like the
                                       recorded topic: x forward, y left, z up. ≈ 0 at rest.
      linear_acceleration_world.x/y/z  the same in the world frame (ENU: x east, y north, z up)
      angular_velocity.x/y/z           the gyro, copied unchanged (rad/s), so this one topic holds
                                       everything the tag_to_imu_format IMU columns need
    R is the autopilot's attitude estimate (imu/data orientation, ENU world <- FLU body, as MAVROS
    publishes it). Rows without a usable orientation get blank accelerations.
    """
    q_cols = [f"orientation.{a}" for a in "xyzw"]
    f_cols = [f"linear_acceleration.{a}" for a in "xyz"]
    w_cols = [f"angular_velocity.{a}" for a in "xyz"]
    s_imu = _find_series(data, q_cols + f_cols + w_cols, prefer=("/imu/data",))
    if s_imu is None:
        return None
    q = np.stack([s_imu.cols[c] for c in q_cols], 1).astype(float)
    f = np.stack([s_imu.cols[c] for c in f_cols], 1).astype(float)
    qn = np.linalg.norm(np.nan_to_num(q), axis=1)
    good_q = np.isfinite(q).all(1) & (qn > 0.5)
    # mavros fills (0, 0, 0, 1) when the message carries no orientation (e.g. imu/data_raw)
    if not good_q.any() or np.all(q[good_q, :3] == 0):
        return None
    good_f = np.isfinite(f).all(1)
    if g is None:
        mag = np.linalg.norm(f[good_f], axis=1)
        if len(mag) == 0:
            return None
        g_val, g_from = float(np.median(mag)), "median |accelerometer| over the recording"
    else:
        g_val, g_from = float(g), "fixed (GRAVITY_MS2)"
    ok = good_q & good_f
    R = quat_to_mat(q[ok] / qn[ok, None])                      # body -> world
    a_body = np.full_like(f, np.nan)
    a_world = np.full_like(f, np.nan)
    a_body[ok] = f[ok] - g_val * R[:, 2, :]                    # R^T e_z = third row of R
    a_world[ok] = np.einsum("nij,nj->ni", R, f[ok]) - np.array([0.0, 0.0, g_val])
    cols = {}
    for j, a in enumerate("xyz"):
        cols[f"linear_acceleration.{a}"] = a_body[:, j]
    for j, a in enumerate("xyz"):
        cols[f"linear_acceleration_world.{a}"] = a_world[:, j]
    for c in w_cols:
        cols[c] = np.asarray(s_imu.cols[c], float)
    return Series(DERIVED_GRAV, "derived/imu/data/gravity_removed", "derived", s_imu.t, cols,
                  {k: "float" for k in cols}, s_imu.time_source, {},
                  {"kind": "derived", "source": s_imu.name, "gravity_ms2": round(g_val, 4),
                   "gravity_from": g_from, "rows_without_orientation": int((~good_q).sum()),
                   "label": "IMU with gravity removed using the autopilot's attitude"})


DERIVED_TURN = "/derived/turn"
TURN_RATE_AVG_S = 5.0    # trailing (past-only, so usable live) average of the turn rate, s


def _time_mean(t_ns, x, win_s, trailing=False):
    """Moving average over a time window (not a sample count, so uneven stamps are fine): centred, or
    trailing = only the last win_s seconds up to each sample (uses no future data, so it can be computed
    live). NaNs are skipped; NaN where the window holds no values."""
    t = (np.asarray(t_ns, np.int64) - int(t_ns[0])) / 1e9
    ok = np.isfinite(x)
    c = np.r_[0.0, np.cumsum(np.where(ok, x, 0.0))]
    n = np.r_[0, np.cumsum(ok)]
    back, ahead = (win_s, 0.0) if trailing else (win_s / 2, win_s / 2)
    lo = np.searchsorted(t, t - back, side="left")
    hi = np.searchsorted(t, t + ahead, side="right")
    cnt = n[hi] - n[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, (c[hi] - c[lo]) / np.maximum(cnt, 1), np.nan)


def turn_series(data: BagData, grav: Series | None = None) -> Series | None:
    """
    How the ROV is turning, on the IMU's own times:
      turn_rate, turn_rate_deg_s   rate the HEADING changes (rad/s, deg/s), + = turning left: the rate of the
                                   nose's horizontal direction, (w_y sin roll + w_z cos roll) / cos pitch, so
                                   pitching and rolling don't count as turning (the gyro's own z only equals
                                   it when level). Gyro-based; the attitude only supplies roll and pitch.
      turn_rate_avg                turn_rate averaged over the last TURN_RATE_AVG_S seconds (rad/s). Past
                                   samples only, so it can be computed the same way live. ≈ 0 going straight.
      acc_lateral                  horizontal acceleration across the heading (m/s², + = toward the left),
                                   gravity removed. ≈ 0 at rest and on average going straight: a quick check of
                                   the gravity removal.
    """
    q_cols = [f"orientation.{a}" for a in "xyzw"]
    f_cols = [f"linear_acceleration.{a}" for a in "xyz"]
    w_cols = [f"angular_velocity.{a}" for a in "xyz"]
    s_imu = _find_series(data, q_cols + f_cols + w_cols, prefer=("/imu/data",))
    grav = grav if grav is not None else data.series.get(DERIVED_GRAV) or gravity_removed_series(data)
    if s_imu is None or grav is None or len(grav.t) != len(s_imu.t):
        return None
    q = np.stack([s_imu.cols[c] for c in q_cols], 1).astype(float)
    w = np.stack([s_imu.cols[c] for c in w_cols], 1).astype(float)
    a_w = np.stack([grav.cols[f"linear_acceleration_world.{a}"] for a in "xyz"], 1)
    qn = np.linalg.norm(np.nan_to_num(q), axis=1)
    ok = np.isfinite(q).all(1) & (qn > 0.5) & np.isfinite(w).all(1)
    n = len(s_imu.t)
    rate = np.full(n, np.nan)
    acc_lat = np.full(n, np.nan)
    R = quat_to_mat(q[ok] / qn[ok, None])                          # body -> world (ENU)
    fwd = R[:, :2, 0]                                              # body x (nose) projected on the horizontal
    fn = np.linalg.norm(fwd, axis=1)                               # = cos(pitch)
    good = fn > 0.2                                                # nose not pointing straight up/down
    # rate of the nose's horizontal direction (the yaw / heading rate):
    #   (w_y sin(roll) + w_z cos(roll)) / cos(pitch), with sin/cos(roll)·cos(pitch) = R[2,1], R[2,2]
    with np.errstate(invalid="ignore", divide="ignore"):
        hr = (w[ok, 1] * R[:, 2, 1] + w[ok, 2] * R[:, 2, 2]) / fn ** 2
    rate[ok] = np.where(good, hr, np.nan)
    left = np.full((len(fwd), 2), np.nan)
    left[good] = np.stack([-fwd[good, 1], fwd[good, 0]], 1) / fn[good, None]
    acc_lat[ok] = np.einsum("nj,nj->n", left, a_w[ok, :2])
    cols = {"turn_rate": rate, "turn_rate_deg_s": np.degrees(rate),
            "turn_rate_avg": _time_mean(s_imu.t, rate, TURN_RATE_AVG_S, trailing=True), "acc_lateral": acc_lat}
    return Series(DERIVED_TURN, "derived/turn", "derived", s_imu.t, cols, {k: "float" for k in cols},
                  s_imu.time_source, {},
                  {"kind": "derived", "source": s_imu.name, "turn_rate_avg_s": TURN_RATE_AVG_S,
                   "label": "heading rate (+ = left), its trailing average, and lateral acceleration"})


IMU_MODES = ("rest", "odom")
REST_CHECK_S = 1.0       # seconds after Start and before Stop used for the at-rest IMU check
REST_GYRO_RMS = 0.02     # rad/s: more gyro motion than this during the Start rest = not still
REST_ACC_STD = 0.15      # m/s²: more accelerometer variation than this = not still
# The Stop tilt correction only needs the ROV to be stopped (not travelling); rocking in place
# averages out over ALIGN_S seconds. Measuring a gyro offset at Start needs true stillness.
ALIGN_S = 3.0
ALIGN_GYRO_RMS = 0.25    # rad/s
ALIGN_G_TOL = 0.03       # mean |f| within 3 % of g: no sustained acceleration


def _yaw_enu(q):
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def quat_to_mat(q):
    """(n,4) unit quaternions xyzw -> (n,3,3) rotation matrices (body -> world)."""
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], 1)


def _cumtrapz(y, dt):
    """Cumulative trapezoid integral along axis 0, starting at 0. dt: (n-1,)."""
    out = np.zeros_like(y, dtype=float)
    shape = (-1,) + (1,) * (y.ndim - 1)
    out[1:] = np.cumsum(0.5 * (y[1:] + y[:-1]) * dt.reshape(shape), axis=0)
    return out


def rest_check(t_s, R, f, n_s=REST_CHECK_S, g=G) -> dict:
    """
    At-rest consistency of the IMU at Start and at Stop, straight from the data (no integration).
    At rest the accelerometer must read gravity only, so f should equal R^T [0, 0, g]:
      residual_body   f - R^T g, averaged (m/s², x fwd, y left, z up): what will leak into the
                      integration as a false acceleration
      tilt_mismatch   angle between the measured gravity direction and the one the quaternion
                      implies (deg); 1° ≈ 0.17 m/s² of false horizontal acceleration
      g_measured      |f| (should be ≈ 9.81)
    The drift correction removes a leak that stays the same from Start to Stop. If the residual
    CHANGES between Start and Stop, the leftover is roughly an arch peaking near
    |change| × T / 8 in the middle of the window.
    """
    out = {}
    T = float(t_s[-1] - t_s[0])
    gw = np.array([0.0, 0.0, g])
    for name, m in (("start", t_s <= t_s[0] + n_s), ("stop", t_s >= t_s[-1] - n_s)):
        if m.sum() < 2:
            continue
        g_b = np.einsum("nji,j->ni", R[m], gw)                 # R^T g, gravity in the body frame
        fm, gm = f[m].mean(0), g_b.mean(0)
        cosang = np.dot(fm, gm) / max(np.linalg.norm(fm) * np.linalg.norm(gm), 1e-9)
        out[name] = {"residual_body": (f[m] - g_b).mean(0).round(4).tolist(),
                     "tilt_mismatch_deg": round(float(np.degrees(np.arccos(np.clip(cosang, -1, 1)))), 3),
                     "g_measured": round(float(np.linalg.norm(f[m], axis=1).mean()), 4),
                     "accel_noise_std": round(float(np.linalg.norm(f[m].std(0))), 4)}
    if "start" in out and "stop" in out:
        d = np.array(out["stop"]["residual_body"]) - np.array(out["start"]["residual_body"])
        out["change_body"] = d.round(4).tolist()
        out["arch_estimate_m_s"] = round(float(np.linalg.norm(d[:2]) * T / 8), 3)
    return out


def _quat_from_rp(roll, pitch, yaw=0.0):
    cr, sr, cp, sp = np.cos(roll / 2), np.sin(roll / 2), np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    return np.array([sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
                     cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy])


def _propagate(q0, w, t_s):
    """Integrate body rates w (n,3) from attitude q0 (midpoint rule)."""
    q = np.empty((len(t_s), 4))
    q[0] = q0
    dt = np.diff(t_s)
    for k in range(len(t_s) - 1):
        rot = 0.5 * (w[k] + w[k + 1]) * dt[k]
        ang = float(np.linalg.norm(rot))
        if ang < 1e-12:
            q[k + 1] = q[k]
            continue
        ax = rot / ang
        sa = np.sin(ang / 2)
        x2, y2, z2, w2 = ax[0] * sa, ax[1] * sa, ax[2] * sa, np.cos(ang / 2)
        x1, y1, z1, w1 = q[k]
        qn = np.array([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                       w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2])
        q[k + 1] = qn / np.linalg.norm(qn)
    return q


def _still(w, f):
    g_rms = float(np.linalg.norm(w.std(0)))
    a_std = float(np.linalg.norm(f.std(0)))
    return (g_rms <= REST_GYRO_RMS and a_std <= REST_ACC_STD), g_rms, a_std


def imu_attitude(t_s, w, f, rest_s=None):
    """
    Attitude from the IMU's own sensors only (no autopilot estimate). Yaw starts at 0, so world
    x is the hull's heading at Start (no compass is used).

      Start tilt     the accelerometer's gravity direction over the first rest_s seconds, with
                     each sample first rotated back to the Start attitude using the gyro, so a
                     little rocking during that time doesn't bias it. Its magnitude is used as g.
      Gyro offset    measured over the same seconds IF the vehicle is still there; otherwise 0
                     (the gyro's own calibration at boot is trusted).
      Propagation    gyro integration (midpoint rule).
      Stop check     if the last rest_s seconds are still too, the accelerometer's gravity there
                     shows how far the integrated tilt drifted; the constant gyro offset that
                     explains it is removed (roll/pitch only - yaw drift can't be seen this way).
    Returns (q (n,4) xyzw body->world, info).
    """
    rest_s = REST_CHECK_S if rest_s is None else rest_s
    rest = t_s <= t_s[0] + rest_s
    if rest.sum() < 3:
        rest = np.arange(len(t_s)) < 3
    end = t_s >= t_s[-1] - max(rest_s, ALIGN_S)
    still, g_rms, a_std = _still(w[rest], f[rest])
    _, g_rms2, a_std2 = _still(w[end], f[end])
    bias = w[rest].mean(0) if still else np.zeros(3)

    def start_attitude(wc):
        qr = _propagate(np.array([0.0, 0.0, 0.0, 1.0]), wc[rest], t_s[rest])
        fr = np.einsum("nij,nj->ni", quat_to_mat(qr), f[rest]).mean(0)     # in the Start frame
        return fr, _quat_from_rp(float(np.arctan2(fr[1], fr[2])), float(np.arctan2(-fr[0], np.hypot(fr[1], fr[2]))))

    fr, q0 = start_attitude(w - bias)
    g = float(np.linalg.norm(fr))
    q = _propagate(q0, w - bias, t_s)
    g_end = float(np.linalg.norm(f[end].mean(0)))
    # rocking moves gravity between the axes (large accel variation) but averages out in the comparison,
    # so only "no sustained acceleration" (mean |f| ≈ g) and moderate rotation are required here
    stop_still = (g_rms2 <= ALIGN_GYRO_RMS and abs(g_end / g - 1) <= ALIGN_G_TOL)
    info = {"attitude": "IMU only (gyro + accelerometer); autopilot orientation not used",
            "start_still": bool(still), "start_gyro_rms_rad_s": round(g_rms, 4), "start_accel_std": round(a_std, 4),
            "stop_still": bool(stop_still), "stop_gyro_rms_rad_s": round(g_rms2, 4), "stop_accel_std": round(a_std2, 4),
            "gyro_offset_source": "measured at Start (still)" if still else "none - Start not still, gyro boot calibration trusted",
            "rest_used_s": round(float(t_s[rest][-1] - t_s[0]), 3), "gravity_measured": round(g, 4)}

    if stop_still and end.sum() >= 3 and not end[0]:
        dt = np.diff(t_s)
        for _ in range(4):                       # refine: the tilt error is nearly linear in the offset
            R = quat_to_mat(q)
            pred = np.einsum("nji,j->ni", R[end], np.array([0.0, 0.0, 1.0])).mean(0)
            pred /= np.linalg.norm(pred)
            meas = f[end].mean(0) / np.linalg.norm(f[end].mean(0))
            d = R[end][len(R[end]) // 2] @ (pred - meas)          # world-frame tilt error at Stop
            phi = np.array([d[1], -d[0]])                          # rotation error about world x, y
            M = _cumtrapz(R, dt)[-1][:2]                           # how a body offset turns into it
            db = np.linalg.lstsq(M, phi, rcond=None)[0]
            bias = bias + db
            fr, q0 = start_attitude(w - bias)
            q = _propagate(q0, w - bias, t_s)
        R = quat_to_mat(q)
        pred = np.einsum("nji,j->ni", R[end], np.array([0.0, 0.0, 1.0])).mean(0)
        meas = f[end].mean(0)
        ang = np.degrees(np.arccos(np.clip(pred @ meas / np.linalg.norm(pred) / np.linalg.norm(meas), -1, 1)))
        info["stop_alignment"] = (f"applied over the last {ALIGN_S:.0f} s: gyro offset chosen so the tilt matches the "
                                  f"accelerometer at Stop (left over {ang:.2f}°)")
    else:
        info["stop_alignment"] = ("not applied - the ROV is still travelling or accelerating at Stop" if not stop_still
                                  else "not applied")
    info["gyro_bias_rad_s"] = np.round(bias, 5).tolist()
    r0, p0, _ = quat_to_euler_deg(*q[:1].T)
    info["start_roll_deg"], info["start_pitch_deg"] = round(float(r0[0]), 3), round(float(p0[0]), 3)
    return q, info


def integrate_imu(data: BagData, start_s: float, stop_s: float, mode: str = "rest",
                  imu: str | None = None, odom: str | None = None) -> Series | None:
    """
    Velocity from the IMU alone, between start_s and stop_s (seconds since the first frame).
    The autopilot's orientation estimate is NOT used; only the IMU's gyro (angular_velocity)
    and accelerometer (linear_acceleration), body FLU:

      Attitude R               from imu_attitude(): roll/pitch from the accelerometer while at
                               rest at Start, gyro offset from the same rest, then gyro
                               integration. Yaw starts at 0 = the heading at Start.
      Gravity g                the magnitude the accelerometer reads at rest (not 9.81)
      World acceleration       a = R f - [0, 0, g]
      World velocity           v = integral of a (trapezoid, on the IMU's own samples)
      Drift correction         "rest": v = 0 at Start; whatever is left at Stop is drift and is
                               removed linearly over the window. "odom": anchored to odometry.
      Body velocity            surge, sway, heave = R^T v      (nose, left, up)
      Heading frame            forward = body x flattened onto the horizontal

    Start MUST be at rest (the first REST_CHECK_S seconds). info['rest_check'] then shows how far
    the integrated attitude has drifted by Stop (if Stop is at rest too). att.roll/pitch/yaw_deg
    is the IMU-only attitude.
    """
    if mode not in IMU_MODES:
        raise ValueError(f"mode must be one of {IMU_MODES}")
    s_imu = data.series.get(imu) if imu else _find_series(
        data, ["angular_velocity.x", "linear_acceleration.x"], prefer=("/imu/data",))
    if s_imu is None:
        return None
    t_lo, t_hi = data.abs_ns(start_s), data.abs_ns(stop_s)
    m = (s_imu.t >= t_lo) & (s_imu.t <= t_hi)
    if m.sum() < 3:
        return None
    t = s_imu.t[m]
    f = np.stack([s_imu.cols[f"linear_acceleration.{a}"][m] for a in "xyz"], axis=1).astype(float)
    w = np.stack([s_imu.cols[f"angular_velocity.{a}"][m] for a in "xyz"], axis=1).astype(float)
    good = np.isfinite(f).all(1) & np.isfinite(w).all(1)
    t, f, w = t[good], f[good], w[good]
    if len(t) < 3:
        return None
    tsec = (t - t[0]) / 1e9
    dt = np.diff(tsec)
    if tsec[-1] <= 0:
        return None
    q, att_info = imu_attitude(tsec, w, f)               # IMU only, no autopilot estimate
    R = quat_to_mat(q)                                   # body -> world (yaw 0 = heading at Start)
    g = att_info["gravity_measured"]

    a_w = np.einsum("nij,nj->ni", R, f) - np.array([0.0, 0.0, g])
    vel_raw = _cumtrapz(a_w, dt)

    info = {"kind": "derived", "mode": mode, "imu": s_imu.name, "gravity": g, **att_info,
            "window_t_s": [start_s, stop_s], "duration_s": round(float(tsec[-1]), 3),
            "imu_rate_hz": round((len(t) - 1) / max(tsec[-1], 1e-9), 2),
            "imu_samples": int(len(t)), "imu_max_gap_ms": round(float(dt.max() * 1e3), 1),
            "imu_median_dt_ms": round(float(np.median(dt) * 1e3), 2),
            "rest_check": rest_check(tsec, R, f, g=g)}
    v_start = np.zeros(3)
    v_end = np.zeros(3)
    if mode == "odom":
        s_odom = data.series.get(odom) if odom else _find_series(
            data, ["twist.twist.linear.x"], prefer=("global_position/local",))
        if s_odom is None:
            return None
        gap = _max_gap(s_odom.t, GAP_FACTOR)
        v_od = np.stack([interp_linear(s_odom.t, s_odom.cols[f"twist.twist.linear.{a}"],
                                       t[[0, -1]], gap) for a in "xyz"], axis=1)
        if not np.isfinite(v_od).all():
            return None
        v_start, v_end = v_od[0], v_od[1]
        info["v0_from"] = s_odom.name
    else:
        info["v0_from"] = "rest (0) at Start and Stop"
    vel_raw += v_start
    err = vel_raw[-1] - v_end
    vel = vel_raw - err[None, :] * (tsec / tsec[-1])[:, None]
    info["end_error_before_correction"] = err.round(4).tolist()
    info["implied_accel_bias"] = (err / tsec[-1]).round(5).tolist()

    Rb = R                                               # body axes = the IMU's own axes
    to_body = lambda v: np.einsum("nji,nj->ni", Rb, v)  # noqa: E731  R^T v
    body, body_raw, acc_body = to_body(vel), to_body(vel_raw), to_body(a_w)

    nose = Rb[:, :, 0]
    fh = nose[:, :2] / np.maximum(np.linalg.norm(nose[:, :2], axis=1, keepdims=True), 1e-9)
    left = np.stack([-fh[:, 1], fh[:, 0]], 1)

    def heading_frame(v):
        return (v[:, :2] * fh).sum(1), (v[:, :2] * left).sum(1), v[:, 2]

    fwd, side, vert = heading_frame(vel)
    fwd_raw, _, _ = heading_frame(vel_raw)
    afwd, aside, avert = heading_frame(a_w)
    disp = _cumtrapz(vel, dt)
    speed = np.hypot(vel[:, 0], vel[:, 1])
    dist = _cumtrapz(speed, dt)
    fdist = _cumtrapz(fwd, dt)
    surge_d, sway_d = _cumtrapz(body[:, 0], dt), _cumtrapz(body[:, 1], dt)
    hdg = np.degrees(np.unwrap(np.arctan2(fh[:, 1], fh[:, 0])))

    info["distance_m"] = round(float(dist[-1]), 3)
    info["forward_distance_m"] = round(float(fdist[-1]), 3)
    info["surge_distance_m"] = round(float(surge_d[-1]), 3)
    info["sway_distance_m"] = round(float(sway_d[-1]), 3)
    info["travel_angle_deg"] = round(float(np.degrees(np.arctan2(sway_d[-1], surge_d[-1]))), 2) \
        if abs(surge_d[-1]) + abs(sway_d[-1]) > 1e-3 else 0.0
    info["peak_forward_m_s"] = round(float(fwd[np.argmax(np.abs(fwd))]), 3)
    info["mean_forward_m_s"] = round(float(np.mean(fwd)), 3)
    info["peak_sway_m_s"] = round(float(body[np.argmax(np.abs(body[:, 1])), 1]), 3)
    info["min_surge_m_s"] = round(float(body[:, 0].min()), 3)
    info["heading_change_deg"] = round(float(hdg.max() - hdg.min()), 1)

    cols = {"forward_speed": fwd, "sideways_speed": side, "vertical_speed": vert, "speed": speed,
            "distance": dist, "forward_distance": fdist, "forward_speed_raw": fwd_raw,
            "acc_forward": afwd, "acc_sideways": aside, "acc_vertical": avert}
    for i, a in enumerate(("surge", "sway", "heave")):
        cols[a] = body[:, i]
    cols["surge_distance"], cols["sway_distance"] = surge_d, sway_d
    for i, a in enumerate(("surge", "sway", "heave")):
        cols[f"{a}_raw"] = body_raw[:, i]
    for i, a in enumerate(("surge", "sway", "heave")):
        cols[f"acc_{a}"] = acc_body[:, i]
    for i, a in enumerate("enu"):
        cols[f"vel.{a}"] = vel[:, i]
    for i, a in enumerate("enu"):
        cols[f"disp.{a}"] = disp[:, i]
    for i, a in enumerate("enu"):
        cols[f"acc_world.{a}"] = a_w[:, i]
    r_, p_, y_ = quat_to_euler_deg(*q.T)                 # the IMU-only attitude itself
    cols["att.roll_deg"], cols["att.pitch_deg"] = r_, p_
    cols["att.yaw_deg"] = np.degrees(np.unwrap(np.radians(y_)))
    return Series(DERIVED_IMU, "derived/imu_vel", "derived", t, cols,
                  {k: "float" for k in cols}, s_imu.time_source, {}, info)


def rest_check_text(info: dict) -> str:
    """Plain-language reading of info['rest_check']."""
    rc = info.get("rest_check") or {}
    parts = []
    for k in ("start", "stop"):
        if k in rc:
            r = rc[k]
            parts.append(f"{k}: tilt mismatch {r['tilt_mismatch_deg']:.2f}°, residual {r['residual_body']} m/s², "
                         f"|g| {r['g_measured']:.3f}")
    if "change_body" in rc:
        parts.append(f"change start→stop {rc['change_body']} m/s² → expected arch ≈ {rc['arch_estimate_m_s']:.2f} m/s")
    return "; ".join(parts)


def imu_summary(info: dict) -> str:
    """One-line description of an integration result."""
    err = np.round(info.get("end_error_before_correction", []), 3).tolist()
    return (f"IMU velocity {info['window_t_s'][0]:.2f}–{info['window_t_s'][1]:.2f} s ({info['mode']} mode): "
            f"forward distance {info.get('forward_distance_m', 0):.2f} m, surge {info.get('surge_distance_m', 0):.2f} m, "
            f"sway {info.get('sway_distance_m', 0):.2f} m, travel angle {info.get('travel_angle_deg', 0):+.1f}°, "
            f"drift removed {err} m/s  |  at rest: {rest_check_text(info)}")


REFERENCE_TAGS = (0, 20)   # tags fixed relative to the camera (left out of the pixel-centre dialog)


# --------------------------------------------------------------------------- #
# TF tree: any frame relative to any other, in both directions, measured over time
# --------------------------------------------------------------------------- #
DERIVED_TF_PREFIX = "/derived/tf"
TF_EDGE_RE = re.compile(r"\[(.+)->(.+)\]$")


def quat_mul(a, b):
    """Hamilton product of (n,4) xyzw quaternions."""
    ax, ay, az, aw = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    bx, by, bz, bw = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    return np.stack([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz], 1)


def quat_conj(q):
    return q * np.array([-1.0, -1.0, -1.0, 1.0])


def tf_compose(ta, qa, tb, qb):
    """T_a ∘ T_b: pose b expressed through a. (n,3),(n,4) each."""
    return ta + _rotate(qa, tb), quat_mul(qa, qb)


def tf_inverse(t, q):
    qi = quat_conj(q)
    return -_rotate(qi, t), qi


def tf_edges(data: BagData) -> list[dict]:
    """Every edge of the tf tree: {'parent','child','kind':'dynamic'|'static', 'series' | 't','q'}."""
    from bagcache import static_tf_edges
    edges = []
    for s in data.series.values():
        if s.info.get("kind") != "tf":
            continue
        m = TF_EDGE_RE.search(s.name)
        if m and all(f"translation.{a}" in s.cols for a in "xyz") and all(f"rotation.{a}" in s.cols for a in "xyzw"):
            edges.append({"parent": m.group(1).strip("/"), "child": m.group(2).strip("/"),
                          "kind": "dynamic", "series": s})
    for e in static_tf_edges(data.meta):
        edges.append({"parent": e["parent"], "child": e["child"], "kind": "static",
                      "t": np.array(e["translation"], float), "q": np.array(e["rotation_xyzw"], float)})
    return edges


def tf_frames(data: BagData) -> list[str]:
    out = set()
    for e in tf_edges(data):
        out.update((e["parent"], e["child"]))
    return sorted(out)


def _edge_at(data: BagData, e: dict, tq: np.ndarray, tol: int):
    """Edge transform parent->child at times tq: (n,3), (n,4), NaN where not available."""
    n = len(tq)
    if e["kind"] == "static":
        q = e["q"] / np.linalg.norm(e["q"])
        return np.tile(e["t"], (n, 1)), np.tile(q, (n, 1))
    s = e["series"]
    tr = np.stack([s.cols[f"translation.{a}"] for a in "xyz"], 1).astype(float)
    qq = np.stack([s.cols[f"rotation.{a}"] for a in "xyzw"], 1).astype(float)
    if is_camera_locked(s, data.frame_t, tol):
        idx = match_exact(s.t, tq, tol)
        ok = idx >= 0
        t_out, q_out = np.full((n, 3), np.nan), np.full((n, 4), np.nan)
        t_out[ok], q_out[ok] = tr[idx[ok]], qq[idx[ok]]
    else:
        gap = _max_gap(s.t, GAP_FACTOR)
        t_out = np.stack([interp_linear(s.t, tr[:, k], tq, gap) for k in range(3)], 1)
        q_out = slerp_series(s.t, qq, tq, gap)
    with np.errstate(invalid="ignore", divide="ignore"):
        q_out = q_out / np.linalg.norm(q_out, axis=1, keepdims=True)
    return t_out, q_out


def tf_path(edges: list[dict], a: str, b: str, exclude=None, dynamic_only=False):
    """Shortest chain of edges from frame a to frame b: [(edge, forward?)] or None."""
    from collections import deque
    adj: dict = {}
    for e in edges:
        if e is exclude or (dynamic_only and e["kind"] != "dynamic"):
            continue
        adj.setdefault(e["parent"], []).append((e["child"], e, True))
        adj.setdefault(e["child"], []).append((e["parent"], e, False))
    prev = {a: None}
    dq = deque([a])
    while dq:
        u = dq.popleft()
        if u == b:
            break
        for v, e, fwd in adj.get(u, []):
            if v not in prev:
                prev[v] = (u, e, fwd)
                dq.append(v)
    if b not in prev or a == b:
        return None
    path, u = [], b
    while prev[u] is not None:
        pu, e, fwd = prev[u]
        path.append((e, fwd))
        u = pu
    return path[::-1]


def tf_lookup(data: BagData, a: str, b: str, path):
    """Pose of frame b in frame a on every camera frame time: t (n,3), q (n,4), valid mask."""
    tq = data.frame_t
    tol = int(max(1e6, 0.25 * data.frame_period_s * 1e9)) if data.n_frames > 1 else int(1e6)
    n = len(tq)
    t_acc, q_acc = np.zeros((n, 3)), np.tile([0.0, 0.0, 0.0, 1.0], (n, 1))
    for e, fwd in path:
        te, qe = _edge_at(data, e, tq, tol)
        if not fwd:
            te, qe = tf_inverse(te, qe)
        t_acc, q_acc = tf_compose(t_acc, q_acc, te, qe)
    ok = np.isfinite(t_acc).all(1) & np.isfinite(q_acc).all(1)
    return t_acc, q_acc, ok


def _tf_series(name, short, msgtype, t, tr, q, info, mm=False):
    """Series with translation (m, or translation_mm in mm when mm=True) and rotation
    (quaternion + roll/pitch/yaw in degrees)."""
    from bagcache import add_euler_columns, make_quats_continuous
    if mm:
        cols = {f"translation_mm.{a}": tr[:, k] * 1000.0 for k, a in enumerate("xyz")}
        ok = np.isfinite(tr).all(1)
        if ok.any():
            info["translation_mm_mean"] = np.round(tr[ok].mean(0) * 1000.0, 4).tolist()
            info["translation_mm_std"] = np.round(tr[ok].std(0) * 1000.0, 4).tolist()
    else:
        cols = {f"translation.{a}": tr[:, k] for k, a in enumerate("xyz")}
    cols.update({f"rotation.{a}": q[:, k] for k, a in enumerate("xyzw")})
    s = Series(name, short, msgtype, t, cols, {c: "float" for c in cols}, "header", {}, info)
    make_quats_continuous(s)
    add_euler_columns(s)
    return s


def tf_pair_series(data: BagData, a: str, b: str, path=None) -> Series | None:
    """Measured pose of frame b in frame a over time (one direction), translation in mm."""
    edges = tf_edges(data)
    path = path or tf_path(edges, a, b)
    if path is None or not any(e["kind"] == "dynamic" for e, _ in path):
        return None
    tr, q, ok = tf_lookup(data, a, b, path)
    if ok.sum() == 0:
        return None
    chain = " → ".join([a] + [(e["child"] if f else e["parent"]) for e, f in path])
    info = {"kind": "tf_measured", "from": a, "to": b, "chain": chain, "frames_seen": int(ok.sum())}
    return _tf_series(f"{DERIVED_TF_PREFIX}[{a}->{b}]", f"derived/tf[{a}->{b}]", "derived",
                      data.frame_t[ok], tr[ok], q[ok], info, mm=True)


# Words that mark a reference ("zero") frame for a live tag: tag_0_zero, static_tag_0, tag_0_static ...
REF_WORDS = ("zero", "static")
REF_WORD = re.compile(r"(^|[_\-/.:])(?:" + "|".join(REF_WORDS) + r")(?=$|[_\-/.:])", re.I)


def _strip_static(name: str) -> str:
    """'tag_0_zero' / 'static_tag_0' / 'tag_0_static' / 'zero/tag_0' -> 'tag_0' (unchanged if none)."""
    return REF_WORD.sub(lambda m: m.group(1) if m.start() == 0 else "", name).strip("_-/.:")


def static_live_pairs(data: BagData, edges=None) -> list[tuple[str, str]]:
    """
    (reference frame, live frame) pairs, generated automatically for every tag:
    a frame whose name carries a reference word (tag_#_zero, static_tag_#, tag_#_static) is
    paired with the live /tf frame of the same name once that word is removed:
    tag_0_zero <-> tag_0. If the names don't match exactly, it falls back to the live frame
    ending in the same tag number, when exactly one does. The reference frame may come from
    /tf_static or /tf.
    """
    edges = edges if edges is not None else tf_edges(data)
    frames = {f for e in edges for f in (e["parent"], e["child"])}
    refs = sorted(f for f in frames if _strip_static(f) != f)
    live = {f for e in edges if e["kind"] == "dynamic" for f in (e["parent"], e["child"])} - set(refs)
    by_name = {f.lower(): f for f in live}
    pairs = []
    for rf in refs:
        base = _strip_static(rf)
        lf = by_name.get(base.lower())
        if lf is None:
            num = re.search(r"(\d+)$", base)
            cands = [f for f in live if num and re.search(rf"(?<!\d){num.group(1)}$", f)]
            lf = cands[0] if len(cands) == 1 else None
        if lf is not None:
            pairs.append((rf, lf))
    return pairs


def tf_tree_series(data: BagData) -> tuple[list[Series], list[str]]:
    """
    Every live tag against its reference ("zero") frame, generated for every pair found by
    static_live_pairs (tag_N_zero -> tag_N, static_tag_N -> tag_N): the pose of the live tag in
    the reference frame on every camera frame,
        T(tag_N_zero -> tag_N) = inverse(T(root -> tag_N_zero)) * T(root -> tag_N)
    (root = whatever frame both hang from, usually the camera; longer chains are followed).
    It is identity when the tag sits exactly on its zero pose, so translation_mm.x/y/z and
    rotation.*_deg ARE the deviation, along the zero frame's own axes.
    Static edges that are not part of such a pair are listed with their constant value.
    Returns (series, notes).
    """
    edges = tf_edges(data)
    out, notes = [], []
    if data.n_frames == 0:
        return out, notes
    used = set()
    pairs = static_live_pairs(data, edges)
    paired = {a for a, _ in pairs}
    for sf, lf in pairs:
        path = tf_path(edges, sf, lf)
        s = tf_pair_series(data, sf, lf, path=path)
        if s is None:
            notes.append(f"{lf} in {sf}: not measured (no chain through /tf between them)")
            continue
        s.info["deviation_of"] = lf
        out.append(s)
        used.update(id(e) for e, _ in path if e["kind"] == "static")
    unpaired = sorted({f for e in edges if e["kind"] == "static" for f in (e["parent"], e["child"])
                       if _strip_static(f) != f and f not in paired})
    for f in unpaired:
        notes.append(f"{f}: reference frame with no live frame of the same name or tag number in /tf")
    t2 = data.frame_t[[0, -1]]
    for e in edges:
        if e["kind"] != "static" or id(e) in used:
            continue
        q0 = e["q"] / np.linalg.norm(e["q"])
        out.append(_tf_series(f"/tf_static[{e['parent']}->{e['child']}]", f"tf_static[{e['parent']}->{e['child']}]",
                              "geometry_msgs/msg/TransformStamped", t2,
                              np.tile(e["t"], (2, 1)), np.tile(q0, (2, 1)),
                              {"kind": "tf_static", "from": e["parent"], "to": e["child"],
                               "note": "static value (constant)"}, mm=True))
    return out, notes


def tf_tree_text(data: BagData) -> str:
    """The whole tf tree for Bag info: dynamic edges with rate, static edges with values."""
    lines = ["TF tree (all edges):"]
    for e in tf_edges(data):
        if e["kind"] == "dynamic":
            s = e["series"]
            lines.append(f"  /tf         {e['parent']} -> {e['child']}   {len(s.t)} msgs @ {s.rate_hz:.2f} Hz")
        else:
            r, p, y = (float(v[0]) for v in quat_to_euler_deg(*[np.array([c]) for c in e["q"]]))
            lines.append(f"  /tf_static  {e['parent']} -> {e['child']}   t = [{e['t'][0]:+.5f}, {e['t'][1]:+.5f}, "
                         f"{e['t'][2]:+.5f}] m   rpy = [{r:+.2f}, {p:+.2f}, {y:+.2f}] deg")
    dev = [s for s in data.series.values() if s.info.get("deviation_of") and "translation_mm_mean" in s.info]
    if dev:
        lines.append("\nLive tags in their zero frames (inverse(zero) × live; 0 = on the zero pose):")
    for s in sorted(dev, key=lambda s: s.name):
        lines.append(f"  {s.info['to']} in {s.info['from']}: mean {s.info['translation_mm_mean']} mm, "
                     f"std {s.info['translation_mm_std']} mm, {s.info['frames_seen']} frames  ({s.info['chain']})")
    refd = sorted((s for s in data.series.values() if s.info.get("kind") == "tag_ref"),
                  key=lambda s: _tag_sort_key(s.info["tag"]))
    if refd:
        lines.append("\nLive tags against the live reference tags (derived/tag_ref, light blue). Compare the std with "
                     "the zero-frame std above:\nreferencing removes camera/rig motion but adds the reference tag's own "
                     "rotation noise times the distance to it.")
    for s in refd:
        for r, st in s.info.get("refs", {}).items():
            lines.append(f"  {s.info['tag']} vs {st['ref_frame']} ({st['mode']}): mean {st.get('translation_mm_mean')} mm, "
                         f"std {st.get('translation_mm_std')} mm, {st['frames']} frames")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Every live tag against the LIVE reference tags (0 and 20), on every camera frame
# --------------------------------------------------------------------------- #
DERIVED_REF_PREFIX = "/derived/tag_ref"
REF_TAG_CHOICES = (20, 0)          # reference tags offered for the compact exports; the first is the default
DEFAULT_REF_TAG = REF_TAG_CHOICES[0]
ZERO_REF = "zero"                  # export choice: the old reference, each tag's own zero frame (camera-fixed)


def tag_frames(data: BagData, edges=None) -> dict:
    """{tag number: {'live': live frame, 'zero': its zero frame or None}} for every live tag in /tf."""
    edges = edges if edges is not None else tf_edges(data)
    out: dict = {}
    for zf, lf in static_live_pairs(data, edges):
        m = re.search(r"(\d+)$", lf)
        if m:
            out[int(m.group(1))] = {"live": lf, "zero": zf}
    for e in edges:
        f = e["child"]
        m = re.search(r"(\d+)$", f)
        if e["kind"] == "dynamic" and m and "tag" in f.lower() and _strip_static(f) == f:
            out.setdefault(int(m.group(1)), {"live": f, "zero": None})
    return out


def _ref_rel(data: BagData, edges, frames: dict, ref: int, tag: int):
    """Pose of live tag `tag` relative to live tag `ref` on every camera frame: (t (n,3) m, q (n,4), ok, mode, chain).
    mode 'deviation': inverse(Z) * L, with L = T(ref live -> tag live) and Z = T(ref zero -> tag zero), the same
    relation between their zero frames. Identity when the two tags sit as they did at their zero poses, so the
    values are ≈ 0 like derived/tf[tag_N_zero->tag_N], along the tag's zero-frame axes; with the reference tag
    exactly on its zero pose it equals that deviation, and any camera / rig motion shared by both tags cancels.
    mode 'raw': L itself (no zero frames for one of the two)."""
    fr, ft = frames[ref], frames[tag]
    path = tf_path(edges, fr["live"], ft["live"], dynamic_only=True)
    if path is None:
        return None
    tr, q, ok = tf_lookup(data, fr["live"], ft["live"], path)
    chain = " → ".join([fr["live"]] + [(e["child"] if f else e["parent"]) for e, f in path])
    mode = "raw"
    if fr["zero"] and ft["zero"]:
        zpath = tf_path(edges, fr["zero"], ft["zero"])
        live = {fr["live"], ft["live"]}
        if zpath is not None and not any({e["parent"], e["child"]} & live for e, _ in zpath):
            zt, zq, zok = tf_lookup(data, fr["zero"], ft["zero"], zpath)
            tr, q = tf_compose(*tf_inverse(zt, zq), tr, q)
            ok = ok & zok & np.isfinite(tr).all(1) & np.isfinite(q).all(1)
            mode = "deviation"
    return tr, q, ok, mode, chain


def tag_ref_series(data: BagData, refs=REFERENCE_TAGS) -> tuple[list[Series], list[str]]:
    """
    One light-blue topic per live tag, derived/tag_ref[tag_N], with the tag measured against each LIVE
    reference tag (0 and 20) on every camera frame, both in the same topic:
        ref_tag_<R>.translation_mm.x/y/z   mm, along tag N's zero-frame axes
        ref_tag_<R>.rotation.x/y/z/w       quaternion (+ roll/pitch/yaw_deg)
    See _ref_rel: 'deviation' = ≈ 0 at the zero relation (the usual case), 'raw' = the plain relative
    pose when a zero frame is missing. A row is blank for a reference in frames where that reference tag
    or tag N wasn't detected. The reference tags themselves get a topic too (tag 0 against 20 and back).
    Returns (series, notes).
    """
    from bagcache import add_euler_columns, make_quats_continuous
    out, notes = [], []
    if data.n_frames == 0:
        return out, notes
    edges = tf_edges(data)
    frames = tag_frames(data, edges)
    refs = [r for r in refs if r in frames]
    missing = [r for r in REFERENCE_TAGS if r not in frames]
    if missing:
        notes.append(f"reference tag(s) {', '.join(map(str, missing))} not in /tf: no tag_ref columns for them")
    for tag in sorted(frames):
        cols, kinds, info_refs, any_ok = {}, {}, {}, np.zeros(data.n_frames, bool)
        for r in refs:
            if r == tag:
                continue
            rel = _ref_rel(data, edges, frames, r, tag)
            if rel is None or not rel[2].any():
                continue
            tr, q, ok, mode, chain = rel
            tr, q = tr.copy(), q.copy()
            tr[~ok], q[~ok] = np.nan, np.nan
            with np.errstate(invalid="ignore", divide="ignore"):
                q = q / np.linalg.norm(q, axis=1, keepdims=True)
            p = f"ref_tag_{r}"
            for k, a in enumerate("xyz"):
                cols[f"{p}.translation_mm.{a}"] = tr[:, k] * 1000.0
            for k, a in enumerate("xyzw"):
                cols[f"{p}.rotation.{a}"] = q[:, k]
            any_ok |= ok
            info_refs[str(r)] = {"ref_frame": frames[r]["live"], "mode": mode, "chain": chain, "frames": int(ok.sum()),
                                 "translation_mm_mean": np.round(tr[ok].mean(0) * 1000.0, 4).tolist(),
                                 "translation_mm_std": np.round(tr[ok].std(0) * 1000.0, 4).tolist()}
        if not cols:
            continue
        keep = np.nonzero(any_ok)[0]
        cols = {c: v[keep] for c, v in cols.items()}
        live = frames[tag]["live"]
        s = Series(f"{DERIVED_REF_PREFIX}[{live}]", f"derived/tag_ref[{live}]", "derived", data.frame_t[keep],
                   cols, {c: "float" for c in cols}, "header", {},
                   {"kind": "tag_ref", "tag": live, "tag_id": tag, "refs": info_refs,
                    "label": "vs live tag " + " & ".join(info_refs)})
        make_quats_continuous(s)
        add_euler_columns(s)
        out.append(s)
    raw = sorted({s.info["tag"] for s in out for st in s.info["refs"].values() if st["mode"] == "raw"}, key=_tag_sort_key)
    if raw:
        notes.append(f"no zero frames to compare with for {', '.join(raw)}: their tag_ref columns are the plain "
                     "relative pose, not a deviation (≈ 0)")
    return out, notes


def ref_tag_views(data: BagData, ref: int) -> dict:
    """{live tag: Series} for an export referenced to live tag `ref`: the ref_tag_<ref> columns of each
    derived/tag_ref topic, renamed to the tag_to_imu_format names (translation_mm.*, rotation.*) in a series
    called derived/tf[tag_<ref>->tag_N], so the trainer reads them like the zero-frame columns."""
    ser = [s for s in data.series.values() if s.info.get("kind") == "tag_ref"]
    if not ser:
        ser = tag_ref_series(data)[0]
    p = f"ref_tag_{ref}."
    out = {}
    for s in ser:
        if not all(p + c in s.cols for c in TAG_IMU_TF_FIELDS):
            continue
        ok = np.isfinite(s.cols[p + "translation_mm.x"])
        st = s.info["refs"][str(ref)]
        name = f"{st['ref_frame']}->{s.info['tag']}"
        out[s.info["tag"]] = Series(f"{DERIVED_TF_PREFIX}[{name}]", f"derived/tf[{name}]", "derived", s.t[ok],
                                    {c: s.cols[p + c][ok] for c in TAG_IMU_TF_FIELDS},
                                    {c: "float" for c in TAG_IMU_TF_FIELDS}, "header", {},
                                    {"kind": "tag_ref", "tag": s.info["tag"], "ref": ref, "mode": st["mode"]})
    return out


def tag_pixel_position(data: BagData, ser: Series, rectified: bool = True) -> dict | None:
    """
    Lateral tag position from the detection's pixel centre instead of the 3-D pose:
        x = (u - cx) * z / fx,   y = (v - cy) * z / fy      (metres, camera optical frame)
    The pixel centre is much less noisy than the pose's x/y (on surfaceLine1, tag 18: ~6 um vs
    ~41 um in x). Nothing is smoothed: z is the median pose depth (a constant scale). fx, fy, cx, cy come from camera_info: P (rectified image) or K (raw image).
    Adds translation.x_px / translation.y_px to the tf series.
    """
    ci = data.meta.get("camera_info")
    m = re.search(r"(\d+)\]?$", ser.name)
    if not ci or not m:
        return None
    tag_id = int(m.group(1))
    det = next((s for s in data.series.values()
                if s.info.get("kind") == "tag" and s.info.get("tag_id") == tag_id), None)
    if det is None or "centre.x" not in det.cols:
        return None
    P = np.array(ci["p"], float).reshape(3, 4)
    K = np.array(ci["k"], float).reshape(3, 3)
    use_p = rectified and P[0, 0] > 0
    fx, fy, cx, cy = (P[0, 0], P[1, 1], P[0, 2], P[1, 2]) if use_p else (K[0, 0], K[1, 1], K[0, 2], K[1, 2])
    idx = match_exact(det.t, ser.t, int(2e6))
    ok = idx >= 0
    u = np.full(len(ser.t), np.nan)
    v = np.full(len(ser.t), np.nan)
    u[ok] = det.cols["centre.x"][idx[ok]]
    v[ok] = det.cols["centre.y"][idx[ok]]
    # Fixed depth scale: median of the pose z. No filtering anywhere, so every frequency the
    # camera can see is kept. (The pose z is ~57 um noisy; a real 150 um z change would change
    # x/y by < 0.1 %, so a constant z costs nothing and adds no z noise to x/y.)
    zr = ser.cols["translation.z"].astype(float)
    z = float(np.nanmedian(zr)) if np.isfinite(zr).any() else np.nan
    calc = ser.info.setdefault("calc_cols", [])
    for name, arr in (("translation.x_px", (u - cx) * z / fx), ("translation.y_px", (v - cy) * z / fy)):
        ser.cols[name] = arr
        ser.kinds[name] = "float"
        if name not in calc:
            calc.append(name)
    info = {"matched": int(ok.sum()), "of": int(len(ok)), "intrinsics": "P (rectified)" if use_p else "K (raw)",
            "fx": fx, "fy": fy, "cx": cx, "cy": cy, "z_m": z}
    ser.info["pixel_position"] = info
    return info


def _series_sort_key(name: str):
    # camera-related first, then mavros, then the rest, alphabetical inside
    pri = 0 if "detections" in name or name.startswith("/tf") else 1
    return (pri, name)


# --------------------------------------------------------------------------- #
# CSV writing
# --------------------------------------------------------------------------- #
def _fmt_ns(t: int) -> str:
    return f"{t // 1_000_000_000}.{t % 1_000_000_000:09d}"


def _fmt_col(v: np.ndarray, kind: str) -> list[str]:
    if v.dtype == object or v.dtype.kind in "US":
        return [str(x) for x in v]
    if kind in ("int", "bool"):
        return ["" if x != x else str(int(round(x))) for x in v.tolist()]
    return ["" if x != x else f"{x:.10g}" for x in v.tolist()]


def write_csv(res: SyncResult, path: str | Path, meta: dict | None = None, sidecar: bool = False) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = [[_fmt_ns(int(t)) for t in res.t],
            [f"{x:.6f}" for x in (res.t - res.t0) / 1e9],
            [str(int(i)) for i in res.frame_idx] if res.frame_idx is not None else [""] * res.n_rows]
    cols += [_fmt_col(v, k) for v, k in zip(res.values, res.kinds)]
    bad = [n for n, c in zip(["timestamp", "t_s", "frame_idx"] + res.names, cols) if len(c) != res.n_rows]
    if bad:
        raise RuntimeError(f"internal error: column length mismatch in {bad[:5]}")
    header = ["timestamp", "t_s", "frame_idx"] + res.names
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(zip(*cols))
    side = {
        "csv": path.name,
        "rows": res.n_rows,
        "window_t_s": [float((res.t[0] - res.t0) / 1e9), float((res.t[-1] - res.t0) / 1e9)] if res.n_rows else None,
        "window_timestamp": [_fmt_ns(int(res.t[0])), _fmt_ns(int(res.t[-1]))] if res.n_rows else None,
        "frame_idx_range": [int(res.frame_idx[0]), int(res.frame_idx[-1])]
        if res.frame_idx is not None and res.n_rows else None,
        "columns": {n: m for n, m in zip(res.names, res.modes)},
        "series": res.notes,
    }
    if meta:
        side.update(meta)
    if sidecar:
        path.with_suffix(".sync.json").write_text(json.dumps(side, indent=1))
    return path


# --------------------------------------------------------------------------- #
# Clocks
# --------------------------------------------------------------------------- #
CLOCK_TOPICS = ("imu/data", "global_position/local")   # series (name ending) listed in the clock report


def clock_report(data: BagData, patterns=CLOCK_TOPICS) -> str:
    """Which clock the camera, IMU and depth stamps are on, and any clock warnings."""
    fi = data.meta.get("frame_info", {})
    ck = data.meta.get("clock") or {}
    lines = [f"camera {data.camera_topic}: stamps from {fi.get('time_source', '?')}"]
    if ck.get("playback_recording"):
        lines.append(f"bag recorded from a playback at ~{1 / ck['receive_per_header_s']:.2f}x; "
                     f"all topics use their original header stamps (reference {short_name_(ck.get('reference', ''))})")
    names = []
    for s in data.series.values():
        if s.msgtype != "derived" and any(s.name.rstrip("/").endswith(p) for p in patterns):
            names.append(s.name)
            src = {"header": "header stamps, same clock as the camera",
                   "header-converted": "header stamps on a DIFFERENT clock from the camera's - mapped onto it "
                                       "through the recorder's receive times",
                   "receive": "no header - recorder receive time",
                   "receive-mapped": "no header - recorder receive time mapped onto the camera's clock",
                   "receive-corrected": "no header - receive time shifted back by a sibling topic's delay",
                   "autopilot": "the autopilot's own sample times (MAVLink), on the camera's clock"
                   }.get(s.time_source, s.time_source)
            lines.append(f"{s.short}: {src}")
    for w in data.meta.get("warnings", []):
        if any(n in w for n in names) or "playback" in w:
            lines.append("  warning: " + w)
    return "\n".join(lines)


def short_name_(name: str) -> str:
    from bagcache import short_name
    return short_name(name) if name else ""


# --------------------------------------------------------------------------- #
# tag_to_imu_format: a compact, fixed-order CSV for tag -> IMU work (turning and straight runs).
# tag_imu_to_flow_class (further down) uses the same columns with different labels.
# --------------------------------------------------------------------------- #
TAG_IMU_FORMAT = "tag_to_imu_format"
TAG_IMU_ACC_FIELDS = [f"linear_acceleration.{a}" for a in "xyz"]
TAG_IMU_GYRO_FIELDS = [f"angular_velocity.{a}" for a in "xyz"]
TAG_IMU_IMU_FIELDS = TAG_IMU_ACC_FIELDS + TAG_IMU_GYRO_FIELDS
TAG_IMU_TF_FIELDS = [f"translation_mm.{a}" for a in "xyz"] + [f"rotation.{a}" for a in "xyzw"]
# Depth for the export: MAVROS's global_position/local z (metres, NEGATIVE underwater). It has a header
# (MAVROS's stamp of its GLOBAL_POSITION_INT), so autopilot timing pairs it exactly.
DEPTH_TOPIC, DEPTH_COL = "global_position/local", "pose.pose.position.z"


def _tag_sort_key(child: str):
    m = re.search(r"(\d+)$", child)
    return (0, int(m.group(1)), child) if m else (1, 0, child)


def _parse_ref(ref_tag):
    """20 / '20' / 'tag_20' -> 20; None / 'zero' -> ZERO_REF."""
    if ref_tag is None or str(ref_tag).strip().lower() == ZERO_REF:
        return ZERO_REF
    m = re.search(r"(\d+)$", str(ref_tag).strip())
    if not m:
        raise ValueError(f"reference tag must be one of {', '.join(map(str, REF_TAG_CHOICES))} or {ZERO_REF}, "
                         f"not {ref_tag!r}")
    return int(m.group(1))


def tag_to_imu_layout(data: BagData, ref_tag=DEFAULT_REF_TAG) -> tuple[list[tuple[str, str]], list[str]]:
    """
    Column order of the tag_to_imu_format CSV, after t_s (seconds since the export's first row,
    which is 0) and dt_s (seconds since the previous camera frame):
      1. every live tag's deviation, sorted by tag number: translation_mm.x/y/z (mm, along the tag's
         zero-frame axes) and rotation.x/y/z/w (quaternion; identity = no deviation), then <tag>.seen.
         ref_tag = 20 or 0 (default 20): measured against that LIVE reference tag in every frame,
         derived/tf[tag_20->tag_N] (see tag_ref_series): camera / rig motion cancels. Frames where the
         reference tag or tag N wasn't detected are blank with seen = 0. The reference tag itself is
         left out.
         ref_tag = 'zero': the old reference, each tag's own zero frame, derived/tf[tag_N_zero->tag_N]
         (fixed to the camera). Tags without a zero frame are left out.
      2. the IMU with gravity removed (derived/imu/data/gravity_removed, see gravity_removed_series):
         linear_acceleration.x/y/z (m/s², body axes, ≈ 0 at rest) and angular_velocity.x/y/z (rad/s).
         The export fails if it can't be made (no IMU orientation).
      3. depth: global_position/local pose.pose.position.z (metres, negative underwater)
      4. derived/turn.turn_rate_avg: heading rate (rad/s, + = left) averaged over the last 5 s (past only)
    (write_tag_to_imu_csv then adds the two label columns, action and approx_diam;
    write_flow_class_csv adds the five FLOW_LABEL_COLUMNS instead.)
    Returns ([(series_name, column)], notes).
    """
    notes: list[str] = []
    cols: list[tuple[str, str]] = []
    ref = _parse_ref(ref_tag)
    if ref != ZERO_REF:
        views = ref_tag_views(data, ref)
        if not views:
            raise RuntimeError(f"can't reference the tags to tag {ref}: no live tag {ref} in /tf "
                               f"(pick the other reference tag, or '{ZERO_REF}' for the zero frames)")
        for child in sorted(views, key=_tag_sort_key):
            data.series[views[child].name] = views[child]       # removed again by tag_to_imu_sync
            cols += [(views[child].name, c) for c in TAG_IMU_TF_FIELDS]
        modes = {v.info["mode"] for v in views.values()}
        notes.append(f"tags referenced to live tag {ref}: {len(views)} tags, "
                     + ("deviation from their zero relation (≈ 0)" if modes == {"deviation"} else
                        "some as plain relative pose (no zero frames)")
                     + f"; blank and seen = 0 where tag {ref} or the tag wasn't detected")
    else:
        # each live tag's deviation from its zero frame: derived/tf[tag_N_zero->tag_N]
        # (built by tf_tree_series; added here if the caller hasn't done it yet)
        devs = {s.info["deviation_of"]: s for s in data.series.values()
                if s.info.get("deviation_of") and all(c in s.cols for c in TAG_IMU_TF_FIELDS)}
        if not devs and data.n_frames:
            for s in tf_tree_series(data)[0]:
                data.series.setdefault(s.name, s)
                if s.info.get("deviation_of") and all(c in s.cols for c in TAG_IMU_TF_FIELDS):
                    devs[s.info["deviation_of"]] = s
        live = set()
        for s in data.series.values():
            m = TF_EDGE_RE.search(s.name) if s.info.get("kind") == "tf" else None
            if m and _strip_static(m.group(2).strip("/")) == m.group(2).strip("/"):
                live.add(m.group(2).strip("/"))
        no_zero = sorted((live - set(devs)) & {f for f in live if "tag" in f.lower()}, key=_tag_sort_key)
        if not devs:
            notes.append("no tag_N_zero reference frames found, so no tag deviations")
        if no_zero:
            notes.append(f"left out (no zero frame): {', '.join(no_zero)}")
        notes.append("tags referenced to their own zero frames (fixed to the camera)")
        for child in sorted(devs, key=_tag_sort_key):
            cols += [(devs[child].name, c) for c in TAG_IMU_TF_FIELDS]

    grav = data.series.get(DERIVED_GRAV)
    if grav is None:
        grav = gravity_removed_series(data)
        if grav is None:
            raise RuntimeError("can't export this format: derived/imu/data/gravity_removed couldn't be made "
                               "(no imu/data topic with orientation, linear_acceleration and angular_velocity)")
        data.series[grav.name] = grav
    cols += [(grav.name, c) for c in TAG_IMU_IMU_FIELDS]
    notes.append(f"IMU: {grav.short} (gravity removed with the autopilot attitude, "
                 f"g = {grav.info['gravity_ms2']:.4f} m/s², {grav.info['gravity_from']}; gyro unchanged)")

    recorded = [s for s in data.series.values() if s.msgtype != "derived" and s.info.get("kind") == "topic"]
    depth = next((s for s in recorded if s.name.rstrip("/").endswith(DEPTH_TOPIC) and DEPTH_COL in s.cols), None)
    if depth is None:
        notes.append(f"no {DEPTH_TOPIC} topic in this bag, so no depth column")
    else:
        cols.append((depth.name, DEPTH_COL))
        notes.append(f"depth: {depth.short}.{DEPTH_COL} (negative underwater)")

    turn = data.series.get(DERIVED_TURN)
    if turn is None:
        turn = turn_series(data, grav)
        if turn is None:
            raise RuntimeError("can't export this format: derived/turn couldn't be made")
        data.series[turn.name] = turn
    cols.append((turn.name, "turn_rate_avg"))
    notes.append(f"turn rate: {turn.short}.turn_rate_avg (rad/s, + = left, average of the last "
                 f"{TURN_RATE_AVG_S:g} s)")
    return cols, notes


def tag_to_imu_sync(data: BagData, start_s=None, stop_s=None, gap_factor: float = GAP_FACTOR,
                    rate: float | None = None, ref_tag=DEFAULT_REF_TAG) -> tuple[SyncResult, list[str]]:
    """Sync just the tag_to_imu_format columns and put them in that order. ref_tag: 20 (default) or 0 =
    tags measured against that live reference tag, 'zero' = against their own zero frames."""
    before = set(data.series)
    try:
        wanted, notes = tag_to_imu_layout(data, ref_tag)
        if not wanted:
            raise RuntimeError("Nothing to export: " + "; ".join(notes))
        res = sync(data, start_s, stop_s, wanted, gap_factor, rate)
        full = [f"{data.series[n].short}.{c}" for n, c in wanted]
    finally:
        for n in set(data.series) - before:             # the per-export reference views only
            if data.series[n].info.get("kind") == "tag_ref" and n.startswith(DERIVED_TF_PREFIX):
                data.series.pop(n)
    ref = _parse_ref(ref_tag)
    if ref != ZERO_REF and res.n_rows:
        ref_seen = np.zeros(res.n_rows, bool)
        for n, v in zip(res.names, res.values):
            if n.startswith("derived/tf[") and n.endswith(".translation_mm.x"):
                ref_seen |= np.isfinite(v)
        notes.append(f"tag {ref} usable in {100 * ref_seen.mean():.0f}% of this window's rows")
    by_name = {n: i for i, n in enumerate(res.names)}
    order = [by_name[n] for n in full if n in by_name]
    out = SyncResult(t=res.t, t0=res.t0, frame_idx=res.frame_idx, notes=res.notes)
    for i in order:
        out.names.append(res.names[i])
        out.kinds.append(res.kinds[i])
        out.modes.append(res.modes[i])
        out.values.append(res.values[i])
        # after each tag's last column: <tag>.seen = 1 if the tag was detected in this frame, else 0
        name = res.names[i]
        if name.endswith(f".{TAG_IMU_TF_FIELDS[-1]}") and name.startswith("derived/tf["):
            tag = name[: -len(TAG_IMU_TF_FIELDS[-1]) - 1]
            pos = res.values[by_name[f"{tag}.translation_mm.x"]]
            out.names.append(f"{tag}.seen")
            out.kinds.append("int")
            out.modes.append("detected")
            out.values.append(np.isfinite(pos).astype(float))
    return out, notes


def frame_dt(data: BagData, res: SyncResult, rate: float | None = None) -> np.ndarray:
    """Seconds between each row's camera frame and the frame before it in the bag (NaN for the
    bag's first frame). With fixed-rate rows: the row spacing."""
    if res.frame_idx is not None and data.n_frames:
        idx = np.asarray(res.frame_idx, int)
        dt = np.full(len(idx), np.nan)
        ok = idx > 0
        dt[ok] = (data.frame_t[idx[ok]] - data.frame_t[idx[ok] - 1]) / 1e9
        return dt
    dt = np.full(res.n_rows, np.nan)
    if res.n_rows:
        dt[1:] = np.diff(res.t) / 1e9
        dt[0] = 1.0 / rate if rate else np.nan
    return dt


ACTIONS = ("straight", "right", "left")     # allowed values of the action label column


STRAIGHT_DIAM = -1.0                        # approx_diam written for straight runs (no circle)


def _blank(v) -> bool:
    return v is None or (isinstance(v, str) and not v.strip())


def _number(v, what: str) -> float:
    try:
        r = float(v)
    except (TypeError, ValueError):
        r = float("nan")
    if not np.isfinite(r):
        raise ValueError(f"{what} must be a number, not {v!r}")
    return r


def check_labels(action: str | None, approx_diam) -> tuple[str, float | None]:
    """Validate the user's labels for a tag_to_imu_format export (turning and straight runs).
    Returns (action or "", approx_diam or None). A straight run always gets -1 (STRAIGHT_DIAM); a turn
    needs a positive diameter in metres, or blank."""
    action = (action or "").strip().lower()
    if action and action not in ACTIONS:
        raise ValueError(f"action must be one of {', '.join(ACTIONS)} (or empty), not {action!r}")
    if action == "straight":
        if not _blank(approx_diam) and _number(approx_diam, "approx_diam") != STRAIGHT_DIAM:
            raise ValueError(f"straight runs get approx_diam = {STRAIGHT_DIAM:g} automatically; leave it blank")
        return action, STRAIGHT_DIAM
    if _blank(approx_diam):
        return action, None
    r = _number(approx_diam, "approx_diam")
    if r <= 0:
        raise ValueError(f"approx_diam must be a positive number of metres, not {approx_diam!r}")
    return action, r


# --------------------------------------------------------------------------- #
# tag_imu_to_flow_class: the same sensor columns, labelled for the two flow tests
# --------------------------------------------------------------------------- #
FLOW_FORMAT = "tag_imu_to_flow_class"
FLOW_TESTS = ("dist_to_wall", "angle_to_head")      # which test a recording belongs to
WALL_SIDES = ("right", "none", "left")              # classes of the wall-side classifier
NO_WALL = -1.0                                      # dist_to_wall written when wall_side is none
NO_ANGLE = "none"                                   # angle_to_head when the flow-disturbance attachment is not connected
NO_ATTACHMENT = -1.0                                # dist_to_head written when angle_to_head is none
ANGLE_LIMIT_DEG = 360.0                             # |angle_to_head| above this is taken as a typo
# The label columns, in CSV order (after the sensor columns). Every export has all five, so files from
# both tests share one header; the two that belong to the other test are left blank.
#   test            dist_to_wall | angle_to_head
#   wall_side       dist_to_wall test: which side the wall is on (right / none / left)
#   dist_to_wall    dist_to_wall test: distance to the wall, metres; -1 (NO_WALL) when wall_side is none
#   angle_to_head   angle_to_head test: the angle, degrees, or none (NO_ANGLE) = attachment not connected
#   dist_to_head    angle_to_head test: the distance, metres; -1 (NO_ATTACHMENT) when angle_to_head is none
# Rename a column by editing its name here (and in FLOW_TESTS, if it is a test's name).
FLOW_LABEL_COLUMNS = ("test", "wall_side", "dist_to_wall", "angle_to_head", "dist_to_head")


def check_flow_labels(test: str | None, wall_side: str | None = None, dist_to_wall=None,
                      angle_to_head=None, dist_to_head=None) -> dict:
    """Validate the labels of a tag_imu_to_flow_class export. Returns {column: value} for
    FLOW_LABEL_COLUMNS: text for test and wall_side, a float for the others, None = blank.
      dist_to_wall test    wall_side right / none / left, and dist_to_wall >= 0 m. wall_side none always
                           gets dist_to_wall = -1 (NO_WALL); -1 on its own means wall_side none.
      angle_to_head test   angle_to_head in degrees, and dist_to_head >= 0 m. angle_to_head "none" = the
                           flow-disturbance attachment is not connected (baseline); dist_to_head is then
                           always -1 (NO_ATTACHMENT).
    Any label may be left blank. Labels of the other test are refused, so a recording can't end up
    labelled for both. test = None with nothing else given: every label blank."""
    test = (test or "").strip().lower()
    wall_side = (wall_side or "").strip().lower()
    out: dict = dict.fromkeys(FLOW_LABEL_COLUMNS)
    wall_given = bool(wall_side) or not _blank(dist_to_wall)
    angle_given = not _blank(angle_to_head) or not _blank(dist_to_head)
    if not test:
        if wall_given or angle_given:
            raise ValueError(f"say which test these labels belong to: {' or '.join(FLOW_TESTS)}")
        return out
    if test not in FLOW_TESTS:
        raise ValueError(f"test must be one of {', '.join(FLOW_TESTS)}, not {test!r}")
    out["test"] = test
    if test == "dist_to_wall":
        if angle_given:
            raise ValueError("angle_to_head and dist_to_head belong to the angle_to_head test, not dist_to_wall")
        if wall_side and wall_side not in WALL_SIDES:
            raise ValueError(f"wall_side must be one of {', '.join(WALL_SIDES)} (or empty), not {wall_side!r}")
        d = None if _blank(dist_to_wall) else _number(dist_to_wall, "dist_to_wall")
        if wall_side == "none" or (not wall_side and d == NO_WALL):
            if d is not None and d != NO_WALL:
                raise ValueError(f"wall_side none gets dist_to_wall = {NO_WALL:g} automatically; leave it blank")
            wall_side, d = "none", NO_WALL
        elif d is not None:
            if d < 0:
                raise ValueError(f"dist_to_wall must be 0 metres or more, not {dist_to_wall!r} "
                                 "(for a run with no wall, set wall_side to none)")
            if not wall_side:
                raise ValueError("dist_to_wall needs a wall_side: right or left")
        out["wall_side"], out["dist_to_wall"] = wall_side or None, d
        return out
    if wall_given:
        raise ValueError("wall_side and dist_to_wall belong to the dist_to_wall test, not angle_to_head")
    if isinstance(angle_to_head, str) and angle_to_head.strip().lower() == NO_ANGLE:
        if not _blank(dist_to_head) and _number(dist_to_head, "dist_to_head") != NO_ATTACHMENT:
            raise ValueError(f"angle_to_head none gets dist_to_head = {NO_ATTACHMENT:g} automatically; leave it blank")
        out["angle_to_head"], out["dist_to_head"] = NO_ANGLE, NO_ATTACHMENT
        return out
    if not _blank(angle_to_head):
        ang = _number(angle_to_head, "angle_to_head")
        if abs(ang) > ANGLE_LIMIT_DEG:
            raise ValueError(f"angle_to_head is in degrees, within ±{ANGLE_LIMIT_DEG:g}, not {angle_to_head!r}")
        out["angle_to_head"] = ang
    if not _blank(dist_to_head):
        d = _number(dist_to_head, "dist_to_head")
        if d < 0:
            raise ValueError(f"dist_to_head must be 0 metres or more, not {dist_to_head!r} "
                             "(with the attachment not connected, set angle_to_head to none)")
        out["dist_to_head"] = d
    return out


def labels_text(labels: dict) -> str:
    """'test=dist_to_wall, wall_side=left, dist_to_wall=0.3' (blank labels left out)."""
    parts = [f"{k}={v if isinstance(v, str) else format(v, 'g')}" for k, v in labels.items() if v is not None]
    return ", ".join(parts) if parts else "no labels"


def _write_compact_csv(data: BagData, res: SyncResult, path: str | Path, rate: float | None, meta: dict | None,
                       sidecar: bool, fmt: str, labels: dict) -> Path:
    """t_s (the export's Start = 0), dt_s, the synced columns of res, then one column per label, the same
    on every row (None = blank)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dt = frame_dt(data, res, rate)
    t_rel = (res.t - res.t[0]) / 1e9 if res.n_rows else np.zeros(0)      # the export's Start = 0
    cols = [[f"{x:.6f}" for x in t_rel],
            ["" if x != x else f"{x:.9f}" for x in dt.tolist()]]
    cols += [_fmt_col(v, k) for v, k in zip(res.values, res.kinds)]
    for v in labels.values():
        cols.append(["" if v is None else v if isinstance(v, str) else f"{v:g}"] * res.n_rows)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "dt_s"] + res.names + list(labels))
        w.writerows(zip(*cols))
    if sidecar:
        side = {"csv": path.name, "format": fmt, "rows": res.n_rows,
                "first_timestamp": _fmt_ns(int(res.t[0])) if res.n_rows else None,
                "window_t_s": [float((res.t[0] - res.t0) / 1e9), float((res.t[-1] - res.t0) / 1e9)]
                if res.n_rows else None,
                "frame_idx_range": [int(res.frame_idx[0]), int(res.frame_idx[-1])]
                if res.frame_idx is not None and res.n_rows else None,
                "t_s": "seconds since the export's first row (Start = 0)",
                "t_s_zero_in_bag_s": float((res.t[0] - res.t0) / 1e9) if res.n_rows else None,
                "dt_s": "seconds since the previous camera frame in the bag (blank for the bag's first frame)",
                "columns": {n: m for n, m in zip(res.names, res.modes)}, "series": res.notes,
                "labels": labels}
        if meta:
            side.update(meta)
        path.with_suffix(".sync.json").write_text(json.dumps(side, indent=1))
    return path


def write_tag_to_imu_csv(data: BagData, res: SyncResult, path: str | Path, rate: float | None = None,
                         meta: dict | None = None, sidecar: bool = False,
                         action: str | None = None, approx_diam: float | None = None) -> Path:
    """tag_to_imu_format CSV, for turning and straight runs: t_s, dt_s, then the tag tf columns, the IMU
    columns, the depth column and the turn rate, then the two label columns the user typed in for this
    export: action (straight / right / left) and approx_diam (approximate circle diameter, m; -1 for
    straight). Both are the same on every row; blank if not given."""
    action, approx_diam = check_labels(action, approx_diam)
    return _write_compact_csv(data, res, path, rate, meta, sidecar, TAG_IMU_FORMAT,
                              {"action": action or None, "approx_diam": approx_diam})


def write_flow_class_csv(data: BagData, res: SyncResult, path: str | Path, rate: float | None = None,
                         meta: dict | None = None, sidecar: bool = False, test: str | None = None,
                         wall_side: str | None = None, dist_to_wall=None,
                         angle_to_head=None, dist_to_head=None) -> Path:
    """tag_imu_to_flow_class CSV, for the dist_to_wall and angle_to_head tests: the same t_s, dt_s and
    sensor columns as tag_to_imu_format (res comes from tag_to_imu_sync), then the five
    FLOW_LABEL_COLUMNS: test, wall_side, dist_to_wall, angle_to_head, dist_to_head. The same on every
    row; the columns of the other test, and any label not given, are blank."""
    labels = check_flow_labels(test, wall_side, dist_to_wall, angle_to_head, dist_to_head)
    return _write_compact_csv(data, res, path, rate, meta, sidecar, FLOW_FORMAT, labels)


def export_images(data: BagData, res: SyncResult, out_dir: str | Path, progress=None) -> int:
    """Write the full-resolution frames of a sync window as PNGs named <frame_idx>_<timestamp>.png."""
    import cv2
    if res.frame_idx is None or res.n_rows == 0:
        return 0
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    i0, i1 = int(res.frame_idx[0]), int(res.frame_idx[-1])
    n = 0
    for k, t, img in data.iter_full_frames(i0, i1):
        cv2.imwrite(str(out / f"{k:06d}_{_fmt_ns(t)}.png"), img)
        n += 1
        if progress and n % 20 == 0:
            progress(n / (i1 - i0 + 1), f"Writing frame {n}/{i1 - i0 + 1}")
    return n


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _cli_progress(frac, text):
    sys.stderr.write(f"\r{text} ({frac * 100:5.1f}%)   ")
    sys.stderr.flush()
    if frac >= 1.0:
        sys.stderr.write("\n")


# --------------------------------------------------------------------------- #
# IMU self-test: simulated runs where the true surge / sway are known
# --------------------------------------------------------------------------- #
def _euler_to_quat(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = (np.cos(roll / 2), np.sin(roll / 2), np.cos(pitch / 2), np.sin(pitch / 2),
                              np.cos(yaw / 2), np.sin(yaw / 2))
    return np.stack([sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
                     cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy], 1)


def simulate_imu_run(turn_deg=0.0, waves_deg=0.0, bias=(0.0, 0.0, 0.0), noise=0.0, mount_yaw_deg=0.0,
                     roll_err_deg=0.0, pitch_err_per_ms2=0.0, heading0_deg=30.0, cruise=0.5, seed=0,
                     yaw_err_thrust_deg=0.0, thrust_err=(0.0, 0.0, 0.0), return_thrust=False,
                     roll_drift_deg=0.0, gyro_bias=(0.0, 0.0, 0.0), gyro_noise=0.0, return_gyro=False,
                     pitch_osc_deg=0.0, waves_from_start=False, rock_start_deg=0.0):
    """
    A 30 s run: still 3 s, speed up to `cruise` m/s straight along the hull's nose, cruise, slow
    down, still 3 s. True sway is 0 at every moment. Options: a turn of turn_deg during the
    cruise, roll/pitch wave motion, a body-frame accelerometer bias, white noise (m/s²), an IMU
    mounted turned mount_yaw_deg to the left of the hull's nose, a constant roll error in the
    reported attitude, and a pitch error proportional to forward acceleration (an AHRS being
    pulled by acceleration), and a compass error: the reported yaw is off by yaw_err_thrust_deg
    while the thrusters run (magnetic disturbance), although the true heading never changes, and
    an accelerometer error thrust_err (m/s², body) that scales with the forward thruster
    command (thrust ~ 150 µs at cruise). Returns (t_ns, q_imu, f_imu, true_surge, true_sway) at 100 Hz.
    """
    rng = np.random.default_rng(seed)
    fs_hi, T = 1000, 30.0
    t = np.arange(0, T, 1 / fs_hi)
    def smooth(x0, x1, a, b):                       # 0 -> 1 smoothstep between a and b
        z = np.clip((t - a) / (b - a), 0, 1)
        return x0 + (x1 - x0) * z * z * (3 - 2 * z)
    u = smooth(0, cruise, 3, 7) - smooth(0, cruise, 23, 27)
    yaw = np.radians(heading0_deg) + np.radians(turn_deg) * (smooth(0, 1, 9, 21))
    wv = 1.0 if waves_from_start else smooth(0, 1, 1.5, 2.5)       # still during the Start rest
    rock = np.radians(rock_start_deg) * np.sin(2 * np.pi * 0.7 * t) * (1 - smooth(0, 1, 1.2, 2.4))  # Start only
    roll = np.radians(waves_deg) * np.sin(2 * np.pi * 0.3 * t) * wv + rock
    pitch = np.radians(waves_deg) * 0.7 * np.sin(2 * np.pi * 0.21 * t + 1.0) * wv \
        + np.radians(pitch_osc_deg) * np.sin(2 * np.pi * 0.5 * t) * smooth(0, 1, 4, 6)
    q_h = _euler_to_quat(roll, pitch, yaw)
    R_h = quat_to_mat(q_h)
    v_w = R_h[:, :, 0] * u[:, None]                 # moving along the hull nose: zero sway
    a_w = np.gradient(v_w, t, axis=0)
    d = np.radians(mount_yaw_deg)
    Rz = np.array([[np.cos(d), -np.sin(d), 0], [np.sin(d), np.cos(d), 0], [0, 0, 1.0]])
    R_i = R_h @ Rz                                  # IMU frame turned by d about z
    f = np.einsum("nji,nj->ni", R_i, a_w + np.array([0, 0, G])) + np.array(bias)
    # attitude the IMU reports (with errors)
    acc_fwd = np.gradient(u, t)
    # forward thruster command: drag (~ speed²) + acceleration, ~150 µs at cruise
    thr = 150.0 * (u / cruise) ** 2 + 400.0 * acc_fwd if cruise else 0 * u
    f = f + np.outer(thr / 150.0, np.array(thrust_err, float))
    yaw_err = np.radians(yaw_err_thrust_deg) * np.clip(np.abs(thr) / 150.0, 0, 1.5)
    Rze = quat_to_mat(_euler_to_quat(np.zeros(len(t)), np.zeros(len(t)), yaw_err))
    roll_e = np.radians(roll_err_deg) + np.radians(roll_drift_deg) * t / T      # constant + drifting
    rep = Rze @ R_i @ quat_to_mat(_euler_to_quat(roll_e,
                                                 np.radians(pitch_err_per_ms2) * acc_fwd, np.zeros(len(t))))
    # back to quaternions (from rotation matrices)
    def mat_to_quat(M):
        w = np.sqrt(np.maximum(0, 1 + M[:, 0, 0] + M[:, 1, 1] + M[:, 2, 2])) / 2
        x = np.copysign(np.sqrt(np.maximum(0, 1 + M[:, 0, 0] - M[:, 1, 1] - M[:, 2, 2])) / 2, M[:, 2, 1] - M[:, 1, 2])
        y = np.copysign(np.sqrt(np.maximum(0, 1 - M[:, 0, 0] + M[:, 1, 1] - M[:, 2, 2])) / 2, M[:, 0, 2] - M[:, 2, 0])
        z = np.copysign(np.sqrt(np.maximum(0, 1 - M[:, 0, 0] - M[:, 1, 1] + M[:, 2, 2])) / 2, M[:, 1, 0] - M[:, 0, 1])
        return np.stack([x, y, z, w], 1)
    q_rep = mat_to_quat(rep)
    # gyro: the IMU frame's true body rates, w = vee(R^T dR/dt), plus bias and noise
    dR = np.gradient(R_i, t, axis=0)
    W = np.einsum("nji,njk->nik", R_i, dR)
    gyro = np.stack([W[:, 2, 1], W[:, 0, 2], W[:, 1, 0]], 1) + np.array(gyro_bias, float)
    k = slice(None, None, 10)                       # 100 Hz
    f = f[k] + rng.normal(0, noise, f[k].shape) if noise else f[k]
    gyro = gyro[k] + (rng.normal(0, gyro_noise, gyro[k].shape) if gyro_noise else 0.0)
    t_ns = (1_700_000_000.0 * 1e9 + t[k] * 1e9).astype(np.int64)
    out = (t_ns, q_rep[k], f, u[k], np.zeros(len(t_ns)))
    if return_thrust:
        out = out + (thr[k],)
    return out + (gyro,) if return_gyro else out


class _SimBag:
    """Just enough of BagData for integrate_imu."""
    def __init__(self, t_ns, q, f, thr=None, w=None):
        cols = {f"orientation.{a}": q[:, i] for i, a in enumerate("xyzw")}
        cols.update({f"linear_acceleration.{a}": f[:, i] for i, a in enumerate("xyz")})
        if w is not None:
            cols.update({f"angular_velocity.{a}": w[:, i] for i, a in enumerate("xyz")})
        self.series = {"/mavros/imu/data": Series("/mavros/imu/data", "mavros/imu/data", "sensor_msgs/msg/Imu",
                                                  t_ns, cols, {c: "float" for c in cols})}
        if thr is not None:
            self.series[DERIVED_THR] = Series(DERIVED_THR, "derived/thrusters", "derived", t_ns,
                                              {"ch0_us": thr}, {"ch0_us": "float"},
                                              "header", {}, {"kind": "derived", "channels": [0]})
        self.t0 = int(t_ns[0])
        self.meta = {}

    def abs_ns(self, rel_s):
        return int(round(self.t0 + rel_s * 1e9))


IMU_TEST_CASES = [
    ("straight, level, no errors", {}),
    ("pitching ±25° (0.5 Hz) while cruising", dict(pitch_osc_deg=25)),
    ("waves ±5° roll/pitch (still at Start)", dict(waves_deg=5)),
    ("rocking ±5° DURING the Start rest", dict(waves_deg=5, waves_from_start=True)),
    ("90° turn", dict(turn_deg=90)),
    ("autopilot roll off by 3.5° (not used now)", dict(roll_err_deg=3.5)),
    ("autopilot compass swings 30° (not used now)", dict(yaw_err_thrust_deg=30)),
    ("gyro offset 0.01 rad/s, still Start (measured)", dict(gyro_bias=(0.01, -0.008, 0.005))),
    ("gyro offset 0.002 rad/s, Start rocking ±3°, still Stop", dict(gyro_bias=(0.002, -0.0015, 0.001), rock_start_deg=3)),
    ("accel bias 0.04 m/s² + noise", dict(bias=(0.04, -0.03, 0.05), noise=0.02)),
    ("accel bias + noise + pitching ±25° + gyro noise", dict(bias=(0.04, -0.03, 0.05), noise=0.02,
                                                            pitch_osc_deg=25, gyro_noise=0.002)),
    ("IMU mounted 8° left of the nose", dict(mount_yaw_deg=8.0)),
    ("-0.2 m/s² surge error while thrusting", dict(thrust_err=(-0.2, 0.0, 0))),
    ("+0.25 m/s² SWAY error while thrusting", dict(thrust_err=(0.0, 0.25, 0))),
    ("yaw gyro offset 0.003 rad/s, Start rocking", dict(gyro_bias=(0, 0, 0.003), rock_start_deg=3)),
]


def imu_selftest(fn=None, cases=IMU_TEST_CASES, verbose=True):
    """Run integrate_imu (or fn with the same signature) on each simulated case; true sway = 0.
    A case is (name, simulation options[, integrate_imu options])."""
    fn = fn or integrate_imu
    rows = []
    for case in cases:
        name, kw = case[0], case[1]
        fit = case[2] if len(case) > 2 else {}
        t_ns, q, f, u, _, thr, gy = simulate_imu_run(**kw, return_thrust=True, return_gyro=True)
        bag = _SimBag(t_ns, q, f, thr, gy)
        ser = fn(bag, 0.0, (t_ns[-1] - t_ns[0]) / 1e9, "rest", **fit)
        surge, sway = ser.cols["surge"], ser.cols["sway"]
        true_dist = float(np.sum(0.5 * (u[1:] + u[:-1]) * np.diff(t_ns) / 1e9))
        dist = float(np.sum(0.5 * (surge[1:] + surge[:-1]) * np.diff(t_ns) / 1e9))
        row = {"case": name, "surge_rms_err": float(np.sqrt(np.mean((surge - u) ** 2))),
               "sway_peak": float(np.max(np.abs(sway))), "dist_err_pct": 100 * (dist - true_dist) / true_dist,
               "surge_min": float(np.min(surge)), "travel_angle": ser.info.get("travel_angle_deg"),
               "arch": (ser.info.get("rest_check") or {}).get("arch_estimate_m_s"),
               "still": ser.info.get("start_still")}
        rows.append(row)
    if verbose:
        print(f"{'simulated case (true sway = 0, surge >= 0)':44s} {'surge RMS err':>13s} {'min surge':>10s} "
              f"{'peak |sway|':>11s} {'distance err':>12s} {'travel ang':>10s} {'rest-check arch':>15s}")
        for r in rows:
            ta = "" if r["travel_angle"] is None else f"{r['travel_angle']:+.1f}°"
            sw = "" if r["arch"] is None else f"{r['arch']:.3f} m/s"
            print(f"{r['case']:44s} {r['surge_rms_err']:9.3f} m/s {r['surge_min']:+7.3f} {r['sway_peak']:8.3f} m/s "
                  f"{r['dist_err_pct']:+10.1f} % {ta:>10s} {sw:>15s}")
            if r.get("still") is False:
                print("   ^ flagged: Start was not still, so the gyro offset wasn't measured there")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bag", nargs="?", help="bag folder (with metadata.yaml) or the .mcap/.db3 inside it")
    ap.add_argument("--info", action="store_true", help="print topics, rates, time sources, the tf tree and exit")
    ap.add_argument("--start", type=float, help="window start, seconds since first camera frame")
    ap.add_argument("--stop", type=float, help="window stop, seconds since first camera frame")
    ap.add_argument("--out", "-o", help="output CSV (default: <bag>_synced.csv next to the bag)")
    ap.add_argument("--topics", nargs="*", help="only series whose name contains any of these substrings")
    ap.add_argument("--rate", type=float, help="use a fixed output rate (Hz) instead of camera frames")
    ap.add_argument("--gap-factor", type=float, default=GAP_FACTOR,
                    help="blank values inside gaps longer than this x the topic's sample period (default 3)")
    ap.add_argument("--camera", help="image topic to sync to (default: first */image_raw)")
    ap.add_argument("--msg-dir", help="folder of .msg files for custom types not embedded in the bag")
    ap.add_argument("--include-covariance", action="store_true", help="also export covariance arrays")
    ap.add_argument("--export-images", metavar="DIR", help="also write the window's full-res frames as PNG")
    ap.add_argument("--integrate-imu", nargs="?", const="rest", choices=IMU_MODES,
                    help="add IMU-integrated velocity over the window (columns derived/imu_vel.*). "
                         "'rest' (default): ROV still at --start and --stop. "
                         "'odom': anchor to global_position/local velocity (needs GPS/DVL)")
    ap.add_argument("--thrusters", default=",".join(map(str, HORIZONTAL_CHANNELS)),
                    help="rc/out channels of the horizontal thrusters for derived/forward_motion_diag (default 0,1,2,3)")
    ap.add_argument("--tf", nargs="*", metavar="A:B", default=[],
                    help="also add the measured pose of frame B in frame A (and B in A's reverse), e.g. tag_3:tag_7")
    ap.add_argument("--tag-px", dest="tag_px", nargs="*", metavar="TF",
                    help="add unfiltered pixel-centre x/y (translation.x_px / y_px, full bandwidth) to tf "
                         "series containing these words (e.g. tag_18). No smoothing is applied.")
    ap.add_argument("--format", choices=("standard", TAG_IMU_FORMAT, FLOW_FORMAT), default="standard",
                    help=f"'{TAG_IMU_FORMAT}' (turning and straight runs): time since the export's start "
                         "(0 = --start), dt between camera frames, then each tag's deviation (against live tag "
                         "--ref-tag, default 20; translation + quaternion) and a seen flag, the IMU with gravity removed "
                         "(derived/imu/data/gravity_removed: linear_acceleration, angular_velocity), depth and "
                         "the averaged turn rate, then the labels --action and --approx-diam. "
                         f"'{FLOW_FORMAT}' (dist_to_wall and angle_to_head tests): the same columns, then the "
                         f"labels {', '.join(FLOW_LABEL_COLUMNS)}. No orientation. Both ignore --topics and "
                         "--integrate-imu.")
    ap.add_argument("--action", choices=ACTIONS,
                    help=f"{TAG_IMU_FORMAT} only: label written to every row's 'action' column "
                         "(what the ROV is doing in this window). Blank if not given.")
    ap.add_argument("--approx-diam", type=float, metavar="M",
                    help=f"{TAG_IMU_FORMAT} only: approximate circle diameter in metres (e.g. 2.5, 5, 7.5), "
                         "written to every row's 'approx_diam' column. --action straight writes -1 "
                         "automatically. Blank if not given.")
    ap.add_argument("--flow-test", choices=FLOW_TESTS,
                    help=f"{FLOW_FORMAT} only: which test this recording is. Worked out from the labels "
                         "below when you give any, so only needed for an export without labels.")
    ap.add_argument("--wall-side", choices=WALL_SIDES,
                    help=f"{FLOW_FORMAT}, dist_to_wall test: the side the wall is on. 'none' = no wall nearby "
                         f"(open-water baseline); dist_to_wall is then written as {NO_WALL:g} automatically.")
    ap.add_argument("--dist-to-wall", type=float, metavar="M",
                    help=f"{FLOW_FORMAT}, dist_to_wall test: distance to the wall in metres.")
    ap.add_argument("--angle-to-head", metavar="DEG",
                    help=f"{FLOW_FORMAT}, angle_to_head test: the angle in degrees, or 'none' = the flow-disturbance "
                         f"attachment is not connected (baseline); dist_to_head is then written as "
                         f"{NO_ATTACHMENT:g} automatically.")
    ap.add_argument("--dist-to-head", type=float, metavar="M",
                    help=f"{FLOW_FORMAT}, angle_to_head test: the distance in metres.")
    ap.add_argument("--ref-tag", default=str(DEFAULT_REF_TAG),
                    choices=[str(r) for r in REF_TAG_CHOICES] + [ZERO_REF],
                    help=f"{TAG_IMU_FORMAT} / {FLOW_FORMAT}: what each tag's deviation is measured against. "
                         f"{DEFAULT_REF_TAG} (default) or 0 = that LIVE reference tag in every frame, so camera / rig "
                         "motion cancels (columns derived/tf[tag_20->tag_N]; blank where the reference tag isn't "
                         f"seen). '{ZERO_REF}' = each tag's own zero frame (the old columns, derived/tf[tag_N_zero->tag_N]).")
    ap.add_argument("--fcu-time", action="store_true",
                    help="give MAVROS topics the autopilot's own sample times, decoded from the recorded raw "
                         "MAVLink stream (.../mavlink_source). Topics it can't do are left as recorded.")
    ap.add_argument("--sidecar", action="store_true", help="also write <csv>.sync.json with the settings used")
    ap.add_argument("--rebuild", action="store_true", help="ignore the cache and re-read the bag")
    ap.add_argument("--selftest-imu", action="store_true",
                    help="check the IMU velocity maths on simulated runs (true sway = 0) and exit")
    a = ap.parse_args(argv)

    if a.selftest_imu:
        imu_selftest()
        return 0
    if not a.bag:
        ap.error("the bag folder is required")

    t_load = time.time()
    data = load_bag(a.bag, camera_topic=a.camera, progress=_cli_progress, rebuild=a.rebuild,
                    msg_dir=a.msg_dir, include_covariance=a.include_covariance)
    print(f"Loaded in {time.time() - t_load:.1f} s")
    fcu_reports = []
    if a.fcu_time:
        fcu_reports = fcu_time_series(data, a.msg_dir, _cli_progress)
        print("Autopilot timing:\n  " + fcu_text(fcu_reports).replace("\n", "\n  "))
    print("Clocks:\n  " + clock_report(data).replace("\n", "\n  "))
    tf_ser, tf_notes = tf_tree_series(data)
    ref_ser, ref_notes = tag_ref_series(data)
    tf_notes += ref_notes
    for s_ in tf_ser + ref_ser:
        data.series[s_.name] = s_
    for pair in a.tf:
        if ":" not in pair:
            print(f"--tf {pair}: use FRAME_A:FRAME_B")
            continue
        fa, fb = pair.split(":", 1)
        for x, y in ((fa, fb), (fb, fa)):
            s_ = tf_pair_series(data, x, y)
            if s_ is None:
                print(f"--tf {x} -> {y}: no measured path through /tf. Frames: {', '.join(tf_frames(data))}")
            else:
                data.series[s_.name] = s_
    if a.info:
        print(bag_summary(data))
        print("\n" + tf_tree_text(data))
        for n in tf_notes:
            print("  " + n)
        return 0

    for sub in a.tag_px or []:
        for ser in data.series.values():
            if ser.info.get("kind") == "tf" and sub in ser.name:
                info = tag_pixel_position(data, ser)
                print(f"Pixel-centre x/y for {ser.short}: "
                      + (f"{info['matched']}/{info['of']} frames, {info['intrinsics']}" if info
                         else "no matching detections or camera_info; skipped"))
    hdg = heading_series(data)
    if hdg is not None:
        data.series[hdg.name] = hdg
    grav = gravity_removed_series(data)
    if grav is not None:
        data.series[grav.name] = grav
        turn = turn_series(data, grav)
        if turn is not None:
            data.series[turn.name] = turn
    thr = thruster_series(data, [int(x) for x in a.thrusters.split(",") if x.strip()])
    if thr is not None:
        data.series[thr.name] = thr
    if a.integrate_imu:
        lo = a.start if a.start is not None else 0.0
        hi = a.stop if a.stop is not None else float(data.rel(data.frame_t[-1])) if data.n_frames else 1e9
        s_int = integrate_imu(data, lo, hi, a.integrate_imu)
        if s_int is None:
            print("Could not integrate the IMU (no IMU with orientation + linear_acceleration in the window,"
                  " or no odometry for 'odom' mode); skipping.")
        else:
            data.series[s_int.name] = s_int
            print(imu_summary(s_int.info))

    if a.format in (TAG_IMU_FORMAT, FLOW_FORMAT):
        wall = {"wall_side": a.wall_side, "dist_to_wall": a.dist_to_wall}
        angle = {"angle_to_head": a.angle_to_head, "dist_to_head": a.dist_to_head}
        turn_given = [f"--{k}" for k, v in (("action", a.action), ("approx-diam", a.approx_diam)) if v is not None]
        flow_given = [f"--{k.replace('_', '-')}" for k, v in {"flow_test": a.flow_test, **wall, **angle}.items()
                      if v is not None]
        try:
            if a.format == TAG_IMU_FORMAT:
                if flow_given:
                    raise ValueError(f"{', '.join(flow_given)}: wall and angle labels now go in "
                                     f"--format {FLOW_FORMAT}; {TAG_IMU_FORMAT} takes --action and --approx-diam")
                action, diam = check_labels(a.action, a.approx_diam)
                labels = {"action": action or None, "approx_diam": diam}
            else:
                if turn_given:
                    raise ValueError(f"{', '.join(turn_given)}: turn labels go in --format {TAG_IMU_FORMAT}; "
                                     f"{FLOW_FORMAT} takes --wall-side / --dist-to-wall or "
                                     "--angle-to-head / --dist-to-head")
                test = a.flow_test
                if test is None and any(v is not None for v in wall.values()):
                    test = "dist_to_wall"
                if test is None and any(v is not None for v in angle.values()):
                    test = "angle_to_head"
                labels = check_flow_labels(test, **wall, **angle)
        except ValueError as e:
            ap.error(str(e))
        try:
            res, notes = tag_to_imu_sync(data, a.start, a.stop, a.gap_factor, a.rate, a.ref_tag)
        except RuntimeError as e:
            print(e)
            return 1
        if res.n_rows == 0:
            print("No camera frames inside that window.")
            return 1
        out = Path(a.out) if a.out else data.bag_dir.parent / f"{data.bag_dir.name}_{a.format}.csv"
        _write_compact_csv(data, res, out, a.rate, {"bag": str(data.bag_dir), "camera_topic": data.camera_topic,
                                                    "gap_factor": a.gap_factor, "notes": notes,
                                                    "tag_reference": a.ref_tag,
                                                    "autopilot_timed": fcu_reports},
                           a.sidecar, a.format, labels)
        print(f"Wrote {out}  ({res.n_rows} rows x {len(res.names) + 2 + len(labels)} columns, {a.format}, "
              f"tags against {'their zero frames' if a.ref_tag == ZERO_REF else 'live tag ' + a.ref_tag}, "
              f"{labels_text(labels)})")
        for n in notes:
            print("  " + n)
        if a.export_images:
            n = export_images(data, res, a.export_images, _cli_progress)
            print(f"Wrote {n} frames to {a.export_images}")
        return 0

    columns = None
    if a.topics:
        a.topics = list(a.topics) + (["derived/imu_vel"] if a.integrate_imu else []) + \
            ["derived/forward_motion_diag", "derived/heading", "derived/imu/data/gravity_removed", "derived/turn"]
        columns = [(n, c) for n, s in data.series.items()
                   if any(sub in n or sub in s.short for sub in a.topics) for c in s.cols]
        if not columns:
            print(f"No series match {a.topics}. Use --info to list them.")
            return 1

    res = sync(data, a.start, a.stop, columns, a.gap_factor, a.rate)
    if res.n_rows == 0:
        print("No camera frames inside that window.")
        return 1
    out = Path(a.out) if a.out else data.bag_dir.parent / f"{data.bag_dir.name}_synced.csv"
    write_csv(res, out, {"bag": str(data.bag_dir), "camera_topic": data.camera_topic,
                         "gap_factor": a.gap_factor, "fixed_rate_hz": a.rate,
                         "warnings": data.meta.get("warnings", []), "autopilot_timed": fcu_reports},
              sidecar=a.sidecar)
    blanks = sum(int(np.sum(v != v)) if v.dtype != object else 0 for v in res.values)
    print(f"Wrote {out}  ({res.n_rows} rows x {len(res.names) + 3} columns, "
          f"t_s {(res.t[0] - res.t0) / 1e9:.3f} -> {(res.t[-1] - res.t0) / 1e9:.3f}, "
          f"{blanks} blank cells)")
    if a.export_images:
        n = export_images(data, res, a.export_images, _cli_progress)
        print(f"Wrote {n} frames to {a.export_images}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
