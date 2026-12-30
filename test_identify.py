"""Run with: .venv/bin/python -m unittest"""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import identify as I


def step_data(K, tau, th, end, n=600, t0=None, noise=0.0, u0=40.0, du=10.0, y0=150.0):
    t = np.linspace(0, end, n)
    t0 = end * 0.1 if t0 is None else t0
    x = np.maximum(0, t - t0 - th)
    pv = y0 + K * du * (1 - np.exp(-x / tau)) + noise * np.random.default_rng(1).normal(size=n)
    return t, pv, np.where(t >= t0, u0 + du, u0)


class Fit(unittest.TestCase):
    def check(self, K, tau, th, end, tol=0.05, **kw):
        m = I.fit(*I.resample(*step_data(K, tau, th, end, **kw)))
        for k, v in (("gain", K), ("tau", tau), ("deadtime", th)):
            self.assertLess(abs(m[k] - v), tol * abs(v), (k, m[k], v))

    def test_units_and_signs(self):
        self.check(1.7, 6, 2, 60)                     # minutes
        self.check(-0.8, 360, 120, 3600)              # seconds, direct acting
        self.check(250, 0.1, 0.03, 1)                 # hours, large gain
        self.check(170, 6, 2, 60, u0=0.4, du=0.1)     # CO as a fraction

    def test_noise(self):
        self.check(1.7, 6, 2, 60, tol=0.1, noise=0.3)

    def test_uneven_sampling(self):
        t, pv, co = step_data(1.7, 6, 2, 60, n=3000)
        i = np.unique(np.concatenate([[0, 2999], np.random.default_rng(2).choice(3000, 700, replace=False)]))
        m = I.fit(*I.resample(t[i], pv[i], co[i]))
        self.assertAlmostEqual(m["tau"], 6, delta=0.3)
        self.assertAlmostEqual(m["deadtime"], 2, delta=0.15)

    def test_no_movement(self):
        t = np.linspace(0, 10, 100)
        with self.assertRaisesRegex(ValueError, "CO never moves"):
            I.fit(t, t, np.full(100, 50.0))


def level_data(K, th, drift=0.0, end=60.0, n=900, noise=0.0, moves=((10, 5), (25, -5), (40, 0)), u0=50.0):
    """Exact level response to CO moves; drift is the slope before the first move."""
    t = np.linspace(0, end, n)
    co, pv, last = np.full(n, u0), 40 + drift * t, 0.0
    for at, du in moves:
        co[t >= at] = u0 + du
        pv = pv + K * (du - last) * np.maximum(0, t - at - th)
        last = du
    return t, pv + noise * np.random.default_rng(3).normal(size=n), co


class Integrating(unittest.TestCase):
    def check(self, K, th, tol=0.04, **kw):
        t, pv, co = I.resample(*level_data(K, th, **kw))
        m = I.fit(t, pv, co, "integrating")
        self.assertLess(abs(m["gain"] - K), tol * abs(K), m["gain"])
        self.assertLess(abs(m["deadtime"] - th), tol * th + m["dt"], m["deadtime"])
        self.assertAlmostEqual(m["balance_co"], 50 - kw.get("drift", 0) / K, delta=0.2)
        return I.warnings_for(m, t, pv, co)

    def test_recovers_parameters(self):
        self.assertEqual(self.check(0.12, 2), [])
        self.assertEqual(self.check(-0.12, 2, drift=0.2), [])          # outlet valve, unbalanced start
        self.assertEqual(self.check(0.12, 2, moves=((15, 5),)), [])    # one step, never levels out
        self.check(0.12, 2, tol=0.1, noise=0.1)

    def test_step_at_start_is_flagged(self):
        t, pv, co = I.resample(*level_data(0.12, 2, moves=((0.2, 5),)))
        self.assertTrue(any("before the first CO move" in w for w in I.warnings_for(I.fit(t, pv, co, "integrating"), t, pv, co)))

    def test_co_without_effect_is_flagged(self):
        t, pv, co = I.resample(*level_data(0.0, 2, drift=0.2, noise=0.1))
        self.assertTrue(any("straight-line" in w for w in I.warnings_for(I.fit(t, pv, co, "integrating"), t, pv, co)))

    def test_lag_model_points_to_integrating(self):
        t, pv, co = I.resample(*level_data(0.12, 2, moves=((15, 5),)))
        self.assertTrue(any("--model integrating" in w for w in I.warnings_for(I.fit(t, pv, co), t, pv, co)))


class Read(unittest.TestCase):
    def read(self, text, **kw):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.csv"
            p.write_text(text, encoding="utf-8")
            return I.read_csv(p, kw)

    def test_layouts(self):
        rows = [(i, 100 + i, 50) for i in range(30)]
        for head, order in (("", (0, 1, 2)), ("Time,PV,CO\n", (0, 1, 2)), ("CO,time,PV\n", (2, 0, 1)), ("a,b,c\n", (0, 1, 2))):
            t, pv, co, clock, _ = self.read(head + "\n".join(",".join(str(r[k]) for k in order) for r in rows))
            self.assertEqual((t[3], pv[3], co[3], clock), (3, 103, 50, False), head)

    def test_clock_time_is_minutes(self):
        t, *_, clock, skipped = self.read("time,pv,co\n" + "\n".join(f"2026-01-05 08:{i:02d}:30,{i},50" for i in range(30)) + "\nbad,1,1")
        self.assertTrue(clock)
        self.assertAlmostEqual(t[10] - t[0], 10)
        self.assertEqual(skipped, 1)

    def test_ambiguous_header(self):
        with self.assertRaisesRegex(ValueError, "which column is co"):
            self.read("time,pv,valve\n1,2,3\n")


class Command(unittest.TestCase):
    def run_it(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(I.main([str(x) for x in args]), 0)
        return out.getvalue()

    def test_examples(self):
        here = Path(__file__).parent
        for name, model, gain in (("example.csv", "lag", 3.0), ("example-level.csv", "integrating", -0.08)):
            for extra in ([], ["--pv-range", 0, 100], ["--unit", "min"]):
                args = [here / name, "--model", model, *extra]
                self.assertIn("Dead time", self.run_it(*args))
                r = json.loads(self.run_it(*args, "--json"))
                self.assertAlmostEqual(r["gain"], gain, delta=0.01 * abs(gain))
                self.assertEqual(r["tau"] is None, model == "integrating")


if __name__ == "__main__":
    unittest.main()
