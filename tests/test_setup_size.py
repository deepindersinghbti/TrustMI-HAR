"""Tests for scripts/iotj_setup_size.py (IoTJ amendment 6, item 6). Run: python -m pytest tests/test_setup_size.py -q"""
import sys
import zlib
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import iotj_setup_size as M


def test_floors_equal_plan():
    assert M.floors() == M.PLAN_FLOORS


def _orders(R=20):
    tc = pd.DataFrame({"subject": ["p1"] * 30 + ["p2"] * 12, "clip": list(range(30)) + list(range(100, 112))})
    key = lambda p: zlib.crc32(str(p).encode())
    return M.make_orders("d1v2", tc, R, key), key, tc


def test_orders_are_permutations_and_deterministic():
    o1, key, tc = _orders()
    o2 = M.make_orders("d1v2", tc, 20, key)
    for p, (clips, ranks) in o1.items():
        assert (np.sort(ranks, axis=1) == np.arange(len(clips))).all()      # each shuffle is a permutation
        assert np.array_equal(ranks, o2[p][1])                                # keyed: identical on re-run


def test_setups_nested_and_disjoint_from_test():
    o, _, _ = _orders()
    clips, ranks = o["p1"]
    rows = np.r_[clips, clips, 999]                    # two versions per clip, plus a clip outside the list
    rk = M.row_ranks(clips, ranks, rows)
    assert (rk[:, -1] == M.BIG).all()                  # unknown clip is always a test clip
    for d in range(ranks.shape[0]):
        small, big = rk[d] < 10, rk[d] < 15
        assert (small <= big).all()                    # nested across sizes
        assert np.intersect1d(rows[small], rows[~small]).size == 0   # both versions of a clip on the same side
        assert len(np.unique(rows[small])) == 10


def test_sizes_for_half_rule():
    assert [M.SIZES[i] for i in M.sizes_for(108)] == [10, 20, 30, 40, 50]
    assert [M.SIZES[i] for i in M.sizes_for(19)] == []
