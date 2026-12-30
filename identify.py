#!/usr/bin/env python3
"""Identify a gain / time constant / dead time model from a CSV of time, PV, CO.

The fitting method is taken from Loopwright (loopwright/tuning.py, MIT licence).
Models:  lag          PV(s)/CO(s) = K e^(-theta s) / (tau s + 1)
         integrating  PV(s)/CO(s) = K e^(-theta s) / s
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

MAX_POINTS = 1200
NAMES = {
    "time": ("time", "t", "timestamp", "datetime", "date", "minutes", "seconds", "min", "sec"),
    "pv": ("pv", "pv1", "process variable", "process_variable", "measurement"),
    "co": ("co", "op", "out", "out1", "output", "mv", "controller output", "controller_output"),
}
FORMATS = ("%m/%d/%Y %H:%M:%S.%f", "%m/%d/%Y %H:%M:%S", "%m/%d/%Y %H:%M", "%m/%d/%Y %I:%M:%S %p",
           "%m/%d/%Y %I:%M %p", "%H:%M:%S.%f", "%H:%M:%S", "%H:%M")


# ---------------------------------------------------------------- reading
def _number(s):
    try:
        x = float(s)
    except ValueError:
        return None
    return x if math.isfinite(x) else None


def _stamp(s):
    """Minutes for a date/time string, or None."""
    d = None
    try:
        d = datetime.fromisoformat(s)
    except ValueError:
        for f in FORMATS:
            try:
                d = datetime.strptime(s, f)
                break
            except ValueError:
                pass
    if d is None:
        return None
    return (d - datetime(1900, 1, 1, tzinfo=d.tzinfo)).total_seconds() / 60


def _columns(header, wanted):
    """Column indexes of time, PV and CO."""
    low = [h.strip().lower() for h in header]
    out = []
    for i, key in enumerate(("time", "pv", "co")):
        want = wanted.get(key)
        if want is not None:
            if want.strip().lower() in low:
                out.append(low.index(want.strip().lower()))
            elif want.isdigit() and 1 <= int(want) <= len(low):
                out.append(int(want) - 1)
            else:
                raise ValueError(f"there is no column '{want}'; the file has: {', '.join(header)}")
        else:
            out.append(next((low.index(n) for n in NAMES[key] if n in low), None))
    if all(c is None for c in out):
        out = [0, 1, 2]                      # unrecognised or no header: time, PV, CO in order
    if None in out:
        missing = [k for k, c in zip(("time", "pv", "co"), out) if c is None]
        raise ValueError(f"cannot tell which column is {' or '.join(missing)}; "
                         f"use --{missing[0]} NAME. The file has: {', '.join(header)}")
    if len(set(out)) < 3 or max(out) >= len(header):
        raise ValueError("time, PV and CO must be three different columns")
    return out


def read_csv(path, wanted=None):
    """Return t, pv, co arrays, whether time was a clock time, and rows skipped."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        sample = f.read(4096)
        f.seek(0)
        delim = max(",;\t", key=sample.count)
        rows = [r for r in csv.reader(f, delimiter=delim) if any(c.strip() for c in r)]
    if not rows:
        raise ValueError("the file is empty")
    has_header = not any(_number(c.strip()) is not None for c in rows[0])
    cols = _columns(rows[0], wanted or {})
    body = rows[1:] if has_header else rows
    data, skipped, clock = [], 0, None
    for r in body:
        cells = [r[c].strip() if c < len(r) else "" for c in cols]
        pv, co = _number(cells[1]), _number(cells[2])
        t = _number(cells[0]) if clock is not True else None
        if t is None and clock is not False:
            t = _stamp(cells[0])
            if t is not None:
                clock = True
        elif t is not None:
            clock = False
        if None in (t, pv, co):
            skipped += 1
            continue
        data.append((t, pv, co))
    if len(data) < 20:
        raise ValueError(f"only {len(data)} usable rows; at least 20 are needed")
    a = np.array(data)
    if np.any(np.diff(a[:, 0]) < 0):
        raise ValueError("time goes backwards in this file; sort it first (clock times past midnight need a date)")
    a = a[np.concatenate([[True], np.diff(a[:, 0]) > 0])]   # drop repeated times
    if len(a) < 20:
        raise ValueError("fewer than 20 rows have distinct times")
    return a[:, 0], a[:, 1], a[:, 2], bool(clock), skipped


def resample(t, pv, co):
    """Even spacing: PV interpolated, CO held at its last value."""
    n = min(MAX_POINTS, max(len(t), int(round((t[-1] - t[0]) / np.median(np.diff(t)))) + 1))
    g = np.linspace(t[0], t[-1], n)
    tiny = 1e-9 * (t[-1] - t[0])
    return g, np.interp(g, t, pv), co[np.clip(np.searchsorted(t, g + tiny, side="right") - 1, 0, len(t) - 1)]


# ------------------------------------------- fitting (from Loopwright)
def nelder_mead(f, x0, step=0.4, iters=150, tol=1e-6):
    n = len(x0)
    pts = [np.array(x0, float)] + [np.array(x0, float) + step * np.eye(n)[i] for i in range(n)]
    s = sorted(((f(p), i, p) for i, p in enumerate(pts)), key=lambda q: q[:2])
    k = n + 1
    for _ in range(iters):
        if abs(s[-1][0] - s[0][0]) <= tol * (abs(s[0][0]) + 1e-12):
            break
        c, w = np.mean([p for _, _, p in s[:-1]], axis=0), s[-1][2]
        r = c + (c - w)
        fr = f(r)
        if fr < s[0][0]:
            e = c + 2 * (c - w)
            fe = f(e)
            new = (fe, k, e) if fe < fr else (fr, k, r)
        elif fr < s[-2][0]:
            new = (fr, k, r)
        else:
            q = c + 0.5 * ((r if fr < s[-1][0] else w) - c)
            fq = f(q)
            if fq < min(fr, s[-1][0]):
                new = (fq, k, q)
            else:
                b = s[0][2]
                s = [s[0]] + [(f(b + 0.5 * (p - b)), k + i, b + 0.5 * (p - b)) for i, (_, _, p) in enumerate(s[1:])]
                k += n
                s.sort(key=lambda q: q[:2])
                continue
        k += 1
        s = sorted(s[:-1] + [new], key=lambda q: q[:2])
    return s[0][2], s[0][0]


def _delayed(u, n):
    k = int(n)
    i = np.arange(len(u))
    a, b = u[np.maximum(0, i - k)], u[np.maximum(0, i - k - 1)]
    return a + (n - k) * (b - a)


def _lag(u, a):
    y, x = np.empty(len(u)), u[0]
    for i, v in enumerate(u.tolist()):
        y[i] = x
        x += a * (v - x)
    return y


def fit(t, pv, co, kind="lag"):
    """Fit a model to evenly spaced data.

    lag: gain is PV units per CO unit.
    integrating: gain is PV units per time unit per CO unit. A constant slope is
    fitted too, because a level is rarely in exact balance when a test starts.
    """
    if kind not in ("lag", "integrating"):
        raise ValueError(f"unknown model '{kind}'")
    if np.ptp(co) <= 1e-9 * max(1.0, float(np.max(np.abs(co)))):
        raise ValueError("the CO never moves in this data, so there is nothing to identify")
    if np.ptp(pv) <= 1e-12 * max(1.0, float(np.max(np.abs(pv)))):
        raise ValueError("the PV never moves in this data, so there is nothing to identify")
    # Work on a 0-1 scale so that units do not affect the search.
    su, sy = float(np.ptp(co)), float(np.ptp(pv))
    u, y = (co - co[0]) / su, (pv - pv[0]) / sy
    dt, span = float(np.mean(np.diff(t))), float(t[-1] - t[0])

    if kind == "integrating":
        return _fit_integrating(t, pv, co, u, y, su, sy, dt, span)

    def tau_of(z):
        return max(dt / 5, math.exp(min(700, z[0])))

    def linear(z):
        x = _lag(_delayed(u, abs(z[1]) / dt), 1 - math.exp(-dt / tau_of(z)))
        A = np.stack([x, np.ones_like(x)], 1)
        c, *_ = np.linalg.lstsq(A, y, rcond=None)
        yhat = A @ c
        return c, float((y - yhat) @ (y - yhat)), yhat

    def cost(z):
        if abs(z[1]) > span / 2 or z[0] > math.log(span * 5):
            return 1e18
        return linear(z)[1]

    best = None
    for f1 in (0.02, 0.08, 0.25):
        for f2 in (0.005, 0.05, 0.15):
            # The second step is scaled to the record so any time unit works.
            z = nelder_mead(cost, [math.log(f1 * span), f2 * span], step=np.array([0.3, 0.01 * span]), iters=60)
            if best is None or z[1] < best[1]:
                best = z
    z, _ = nelder_mead(cost, best[0], step=np.array([0.1, 0.005 * span]), iters=200, tol=1e-9)
    c, sse, yhat = linear(z)
    return {"kind": kind, "gain": float(c[0]) * sy / su, "tau": float(tau_of(z)), "deadtime": float(abs(z[1])),
            "r2": 1 - sse / float(((y - y.mean()) ** 2).sum()), "model_pv": pv[0] + sy * yhat, "dt": dt}


def _fit_integrating(t, pv, co, u, y, su, sy, dt, span):
    ramp = (t - t[0]) / span

    def linear(z):
        x = np.concatenate([[0.0], np.cumsum(_delayed(u, abs(z[0]) / dt)[:-1])]) * dt / span
        A = np.stack([x, np.ones_like(x), ramp], 1)
        c, _, rank, _ = np.linalg.lstsq(A, y, rcond=1e-9)
        yhat = A @ c
        return c, float((y - yhat) @ (y - yhat)), yhat, rank

    def cost(z):
        return 1e18 if abs(z[0]) > span / 2 else linear(z)[1]

    best = min((nelder_mead(cost, [f * span], step=0.03 * span, iters=60) for f in (0.005, 0.05, 0.15, 0.3)),
               key=lambda q: q[1])
    z, _ = nelder_mead(cost, best[0], step=0.005 * span, iters=200, tol=1e-9)
    c, sse, yhat, rank = linear(z)
    if rank < 3 or c[0] == 0:
        raise ValueError("the CO effect cannot be separated from the level's own drift; include data from before the CO move")
    trend = y - np.polyval(np.polyfit(ramp, y, 1), ramp)
    gain, slope = float(c[0]) * sy / su / span, float(c[2]) * sy / span
    return {"kind": "integrating", "gain": gain, "tau": None, "deadtime": float(abs(z[0])),
            "r2": 1 - sse / float(((y - y.mean()) ** 2).sum()), "model_pv": pv[0] + sy * yhat, "dt": dt,
            "balance_co": float(co[0]) - slope / gain,
            "co_share": 1 - sse / max(1e-12, float(trend @ trend))}


def warnings_for(m, t, pv, co):
    out = []
    span = t[-1] - t[0]
    moves = np.nonzero(np.abs(np.diff(co)) > 0.02 * np.ptp(co))[0]
    if m["r2"] < 0.9:
        out.append(f"R² is only {m['r2']:.3f}: the model does not explain the PV well. Check for load "
                   "changes, valve problems, or the wrong model type.")
    if m["deadtime"] < m["dt"]:
        out.append("The dead time is below one sample interval, so treat it as approximately zero to one sample.")
    if m["kind"] == "integrating":
        if m["co_share"] < 0.8:
            out.append("The CO moves explain little beyond a straight-line drift in the PV, so the gain is doubtful. "
                       "Use a larger or longer CO step, and keep the other flows steady.")
        if len(moves) and moves[0] < 5 and len(moves) < 3:
            out.append("There is little data before the first CO move, so the level's own drift is hard to "
                       "separate from the effect of the CO.")
        return out
    if m["tau"] > span:
        out.append("The time constant is longer than the record. Gain and time constant cannot be trusted; "
                   "the process may be integrating (try --model integrating).")
    elif len(moves) and t[-1] - t[moves[-1]] < m["deadtime"] + 3 * m["tau"] and len(moves) < 3:
        out.append("The record ends before the PV has settled, so gain and time constant are less certain.")
    if m["tau"] < 2 * m["dt"]:
        out.append("The time constant is close to the sample interval. Log faster for a reliable value.")
    if len(moves) and moves[0] < 5:
        out.append("There is little or no steady data before the first CO move. The method assumes the "
                   "process starts settled.")
    elif len(moves):
        a = pv[:moves[0] + 1]
        x = np.arange(len(a))
        p = np.polyfit(x, a, 1)
        drift = abs(p[0]) * len(a)
        if drift > 0.1 * np.ptp(pv) and drift > 3 * np.std(a - np.polyval(p, x)):
            out.append("The PV was already drifting before the first CO move, which distorts the fit.")
    return out


# --------------------------------------------------------------- report
def _svg(t, lines, label):
    W, H, L, B, T = 860, 260, 70, 34, 12
    lo, hi = min(float(y.min()) for y, _, _ in lines), max(float(y.max()) for y, _, _ in lines)
    pad = 0.06 * (hi - lo) or 1.0
    lo, hi = lo - pad, hi + pad
    X = lambda v: L + (v - t[0]) / (t[-1] - t[0]) * (W - L - 14)
    Y = lambda v: T + (hi - v) / (hi - lo) * (H - T - B)
    s = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(label)}">']
    for i in range(5):
        v, x = lo + (hi - lo) * i / 4, t[0] + (t[-1] - t[0]) * i / 4
        s.append(f'<line class="g" x1="{L}" x2="{W-14}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/>'
                 f'<text x="{L-8}" y="{Y(v)+4:.1f}" text-anchor="end">{v:.4g}</text>'
                 f'<text x="{X(x):.1f}" y="{H-10}" text-anchor="middle">{x-t[0]:.4g}</text>')
    for y, cls, _ in lines:
        s.append(f'<polyline class="{cls}" points="' + " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in zip(t, y)) + '"/>')
    return "".join(s) + "</svg>"


def report(name, t, pv, co, m, text, unit):
    e = html.escape
    return f"""<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>Model: {e(name)}</title>
<style>:root{{color-scheme:light dark}}body{{font:16px system-ui;max-width:900px;margin:32px auto;padding:0 16px}}
svg{{width:100%}}text{{font-size:12px;fill:currentColor}}.g{{stroke:#8884}}polyline{{fill:none;stroke-width:2}}
.pv{{stroke:#888}}.model{{stroke:#e0682a}}.co{{stroke:#2a7fd0}}pre{{white-space:pre-wrap;font-size:14px}}</style>
<h1>{e(name)}</h1><pre>{e(text)}</pre>
<h2>PV: measured (grey) and model (orange)</h2>{_svg(t, [(pv, "pv", ""), (m["model_pv"], "model", "")], "PV")}
<h2>CO</h2>{_svg(t, [(co, "co", "")], "CO")}<p>Horizontal axis: {e(unit)} from the start of the data used.</p></html>"""


def main(argv=None):
    p = argparse.ArgumentParser(prog="identify", description="Find gain, time constant and dead time from a CSV of time, PV, CO.")
    p.add_argument("csv", type=Path)
    p.add_argument("--model", choices=("lag", "integrating"), default="lag",
                   help="lag: gain, time constant, dead time (default); integrating: gain and dead time, for tank levels")
    p.add_argument("--time", metavar="COL", help="time column, by name or number (1 = first)")
    p.add_argument("--pv", metavar="COL", help="PV column")
    p.add_argument("--co", metavar="COL", help="CO column")
    p.add_argument("--start", type=float, help="ignore data before this time, measured from the first row")
    p.add_argument("--end", type=float, help="ignore data after this time, measured from the first row")
    p.add_argument("--unit", help="name of the time unit for numeric times, e.g. min or s (label only)")
    p.add_argument("--pv-range", nargs=2, type=float, metavar=("LOW", "HIGH"), help="transmitter range; also gives gain in %%/%%")
    p.add_argument("--co-range", nargs=2, type=float, metavar=("LOW", "HIGH"), default=(0.0, 100.0), help="CO range (default 0 100)")
    p.add_argument("--report", type=Path, metavar="FILE", help="write an HTML report with plots")
    p.add_argument("--json", action="store_true", help="print the result as JSON")
    a = p.parse_args(argv)
    try:
        t, pv, co, clock, skipped = read_csv(a.csv, {"time": a.time, "pv": a.pv, "co": a.co})
        rel = t - t[0]
        keep = (rel >= (a.start if a.start is not None else 0)) & (rel <= (a.end if a.end is not None else rel[-1]))
        if keep.sum() < 20:
            raise ValueError("fewer than 20 rows lie between --start and --end")
        t, pv, co = resample(t[keep], pv[keep], co[keep])
        m = fit(t, pv, co, a.model)
        pct = None
        if a.pv_range:
            sp, sc = a.pv_range[1] - a.pv_range[0], a.co_range[1] - a.co_range[0]
            if sp <= 0 or sc <= 0:
                raise ValueError("ranges must be given as LOW HIGH")
            pct = m["gain"] * sc / sp
        unit = "min" if clock else (a.unit or "time units")
        warn = warnings_for(m, t, pv, co)
        if skipped:
            warn.append(f"{skipped} row(s) with missing or unreadable values were skipped.")
        K, tau, th = m["gain"], m["tau"], m["deadtime"]
        integ = m["kind"] == "integrating"
        per = f"/{unit if ' ' not in unit else 'time unit'}" if integ else ""
        lines = [f"Gain       K     = {K:.4g} PV units{per} per CO unit"]
        if pct is not None:
            lines[0] += f"  ({pct:.4g} %{per} per %)" if integ else f"  ({pct:.4g} %/%)"
        if not integ:
            lines.append(f"Lag        tau   = {tau:.4g} {unit}")
        lines += [f"Dead time  theta = {th:.4g} {unit}", f"Fit        R²    = {m['r2']:.4f}"]
        if integ:
            lines.append(f"Balance    CO    = {m['balance_co']:.4g}  (PV holds steady here, at the loads during the test)")
        lines += ["", f"PV(s)/CO(s) = {K:.4g} e^(-{th:.4g} s) / " + ("s" if integ else f"({tau:.4g} s + 1)")]
        text = "\n".join(lines + [f"\nWarning: {w}" for w in warn])
        if a.report:
            a.report.write_text(report(a.csv.name, t, pv, co, m, text, unit), encoding="utf-8")
    except (ValueError, OSError) as err:
        print(f"identify: {err}", file=sys.stderr)
        return 1
    if a.json:
        print(json.dumps({"model": m["kind"], "gain": K, "gain_percent": pct, "tau": tau, "deadtime": th, "r2": m["r2"],
                          "balance_co": m.get("balance_co"),
                          "time_unit": unit, "warnings": warn}, indent=2, ensure_ascii=False))
    else:
        print(text)
        if a.report:
            print(f"\nReport: {a.report.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
