"""Tests for scripts/iotj_ltt.py (IoTJ amendment 5, B.3). Run: python -m pytest tests/test_ltt.py -q"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import iotj_ltt as M


def test_feasibility_table_and_fixed_sequence():
    M.check_feasibility()                      # stops (SystemExit) on any mismatch


def test_synthetic_validity_and_planted_bug():
    M.check_synthetic(draws=500)


def _toy():
    rng = np.random.default_rng(1)
    rows = []
    for part, n, subj in (("val", 60, "v"), ("test", 40, "p1")):
        for c in range(n):
            rows.append((part, c, "clean", subj))
            for s in ("a", "b", "c"):
                rows.append((part, c, f"s_swap:{s}", subj))
                if c % 2:
                    rows.append((part, c, f"c_swap_same:{s}", subj))
            if c % 3:
                rows.append((part, c, "h_all:jit", subj))
    K = pd.DataFrame(rows, columns=["part", "clip", "condition", "subject"])
    K["cat"] = K.condition.str.split(":").str[0].map({c: i for i, c in enumerate(M.CATS)})
    return K, rng


def test_versions_one_per_clip_and_available():
    K, _ = _toy()
    st = M.build(K[K.part == "test"])
    for seed in range(20):
        v, c = M.draw_versions(st, np.random.default_rng(seed))
        sub = K.loc[v]
        assert (sub["clip"].to_numpy() == st[0]).all()          # one row per clip, in clip order
        assert (sub["cat"].to_numpy() == c).all()
        assert (sub.part == "test").all()


def test_draws_deterministic_and_disjoint():
    K, rng = _toy()
    st_val, st = M.build(K[K.part == "val"]), M.build(K[K.part == "test"])
    A = {"X": rng.random(len(K))}
    W = {"X": rng.random(len(K)) < 0.3}
    g = np.r_[-np.inf, np.quantile(A["X"], np.linspace(0.005, 1, 200)), np.inf]
    a, _ = M.person_draws(st, st_val, A, W, {"X": g}, 5, (700, 1, 1, 0), K["clip"].to_numpy())
    b, _ = M.person_draws(st, st_val, A, W, {"X": g}, 5, (700, 1, 1, 0), K["clip"].to_numpy())
    assert a == b                                               # keyed draws reproduce exactly
    d = pd.DataFrame(a)
    e = d[d.calib == "enroll_n50"]
    assert (e.n_cal + e.n_test == 40).all() and (e.n_cal == 20).all()   # min(50, half of 40)
