"""Monitoring records of the instrumented sections.

Each section is read as four channels -- three horizontal convergence
survey lines and the crown settlement point -- on the time stamps the
record actually carries, which are irregular. The observation model per
channel is

    y(t) = g(t - t0; lambda0) * stat + eps,    eps ~ N(0, sigma^2),

with g the release increment of the declared compressed-exponential
release law, t0 the earliest sample of the section and stat the static
(full-release) value of that channel. Its two time constants and face
release are retained synthetic generator conventions, not a new field
calibration. Fixed-phase reference experiments use a common section
epoch; the free-phase design profiles one start phase per channel.
Actual opening and target registration are required before field fitting.

The per-channel noise amplitude is the digitization scatter of the
record, estimated from standardized second differences: for each interior
triple the linear interpolant through the neighbours is subtracted, the
residual is standardized by its own variance factor, and a
Gaussian-consistent median absolute deviation gives a scale that
is robust to isolated large changes, although smooth signal curvature can
still contribute. The retained noise table is carried alongside, and the
current campaign independently recomputes those scales for comparison.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CHANNEL_ORDER = ("SL01-SL02", "SL03-SL04", "SL05-SL06", "GD")
CHORD_CHANNELS = CHANNEL_ORDER[:3]
CROWN_CHANNEL = "GD"

# frozen per-channel noise amplitudes of the record (mm)
SIGMA_MM = {
    ("DK0+935", "SL01-SL02"): 4.776,
    ("DK0+935", "SL03-SL04"): 6.220,
    ("DK0+935", "SL05-SL06"): 8.709,
    ("DK0+935", "GD"): 3.484,
    ("DK0+915", "SL01-SL02"): 6.669,
    ("DK0+915", "SL03-SL04"): 10.078,
    ("DK0+915", "SL05-SL06"): 3.498,
    ("DK0+915", "GD"): 4.223,
}

# release law (frozen)
LAM_F = 0.30
BETA = 1.178
T_REL = 7.576


def release_increment(dt_day, lam0: float) -> np.ndarray:
    """g(dt; lambda0) = lambda(t0 + dt) - lambda(t0)."""
    dt = np.asarray(dt_day, dtype=float)
    x0 = np.log((1.0 - LAM_F) / (1.0 - float(lam0))) ** (1.0 / BETA)
    return (1.0 - float(lam0)) * (
        1.0 - np.exp(x0 ** BETA - ((x0 * T_REL + dt) / T_REL) ** BETA))


@dataclass(frozen=True)
class Channel:
    section: str
    channel: str
    t_day: np.ndarray        # sorted source time stamps
    y_mm: np.ndarray
    dt_day: np.ndarray       # time since the section's earliest sample
    sigma_mm: float


def _collapse_duplicate_times(t: np.ndarray, y: np.ndarray,
                              tol: float = 1e-9):
    order = np.argsort(t, kind="stable")
    t, y = t[order], y[order]
    keep_t, keep_y = [], []
    i = 0
    while i < len(t):
        j = i + 1
        while j < len(t) and (t[j] - t[i]) <= tol:
            j += 1
        keep_t.append(float(np.mean(t[i:j])))
        keep_y.append(float(np.mean(y[i:j])))
        i = j
    return np.asarray(keep_t), np.asarray(keep_y)


def robust_sigma(t: np.ndarray, y: np.ndarray) -> float:
    """Standardized second-difference noise scale of one channel."""
    t, y = _collapse_duplicate_times(t, y)
    if len(t) < 3:
        return float("nan")
    span = t[2:] - t[:-2]
    a = (t[2:] - t[1:-1]) / span
    b = (t[1:-1] - t[:-2]) / span
    eps = y[1:-1] - a * y[:-2] - b * y[2:]
    return float(1.4826 * np.median(np.abs(eps / np.sqrt(1.0 + a * a
                                                         + b * b))))


def load_section(csv_path: str | Path, section: str) -> list[Channel]:
    """Read one section's four channels from a materialized CSV."""
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    tcol = ("day_of_year_day" if "day_of_year_day" in rows[0]
            else "time_day")
    ycol = ("cumulative_deformation_mm"
            if "cumulative_deformation_mm" in rows[0] else "deformation_mm")
    by_channel: dict[str, list] = {}
    for r in rows:
        name = r["series"].replace(section, "")
        by_channel.setdefault(name, []).append(
            (float(r[tcol]), float(r[ycol])))
    t0 = min(min(v[0] for v in vals) for vals in by_channel.values())
    out = []
    for name in CHANNEL_ORDER:
        vals = sorted(by_channel[name], key=lambda v: v[0])
        t = np.array([v[0] for v in vals], float)
        y = np.array([v[1] for v in vals], float)
        out.append(Channel(section=section, channel=name, t_day=t, y_mm=y,
                           dt_day=np.maximum(t - t0, 0.0),
                           sigma_mm=SIGMA_MM[(section, name)]))
    return out


def grids_and_sigmas(channels: list[Channel]):
    """Time grids and noise amplitudes in the four-functional order."""
    idx = {c.channel: c for c in channels}
    grids = [idx[k].dt_day for k in CHANNEL_ORDER]
    sig = [idx[k].sigma_mm for k in CHANNEL_ORDER]
    return grids, sig
