"""Tests for the cross-person bench (docs/plan_iotj_2026-12-03.md, Part A.3 and Checks 3).
Synthetic tests need nothing; the real-data test needs the built datasets and is skipped without them.
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_xswap.py -q
"""
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from trustmi.operators import _resample                                        # noqa: E402
from trustmi.xswap import CrossPersonBank, XOPS                                # noqa: E402

T, C = 12, 3


def fake_bank(subjects, groups, ys, lens, gidx0, seed):
    """An object with the attributes CrossPersonBank uses; valid samples non-zero, padding exactly 0."""
    r = np.random.default_rng(seed)
    N = len(ys)
    x = r.normal(size=(N, T, C)) + 3.0                     # never 0 in the valid part
    for i, L in enumerate(lens):
        x[i, L:] = 0.0
    return SimpleNamespace(x=x, shape=x.shape, lens=np.asarray(lens), y=np.asarray(ys), N=N, T=T, C=C,
                           subject=np.asarray(subjects), group=np.asarray(groups),
                           gidx=np.arange(N) * 3 + gidx0)


def setup(seed=0):
    r = np.random.default_rng(seed)
    nt, nd = 40, 60
    tgt = fake_bank([1] * nt, r.choice(["a", "b", "c"], nt), r.integers(0, 3, nt), r.integers(5, T + 1, nt), 7, 1)
    tgt.group[:3] = "z"                                    # no donor has group z: must be unavailable
    don = fake_bank(r.choice([2, 3], nd), r.choice(["a", "b", "c"], nd), r.integers(0, 3, nd),
                    r.integers(5, T + 1, nd), 1000, 2)
    return tgt, don


def find_donor(row, L, don):
    """Every donor clip whose resampled valid part equals this output row (independent of the bank's choice)."""
    return [j for j in range(don.N) if np.allclose(row[:L], _resample(don.x[j, :don.lens[j]], L))]


@pytest.mark.parametrize("op", XOPS)
def test_rules_padding_and_unavailable(op):
    tgt, don = setup()
    xn, avail, dy, dsub = CrossPersonBank(tgt, don).apply(op)
    assert xn.dtype == np.float32 and xn.shape == tgt.x.shape
    assert not avail[:3].any()                                          # group z: no donor, never relaxed
    assert np.array_equal(xn[:3], tgt.x[:3].astype(np.float32))         # unavailable rows keep the clean input
    for i in np.flatnonzero(avail):
        L = tgt.lens[i]
        assert (xn[i, L:] == 0).all()                                   # padding stays exactly 0
        js = find_donor(xn[i].astype(float), L, don)
        assert js, f"row {i}: output is not any donor clip"
        ok = [j for j in js if don.subject[j] != tgt.subject[i] and don.group[j] == tgt.group[i]
              and ((don.y[j] == tgt.y[i]) if op == "x_swap_same" else (don.y[j] != tgt.y[i]))]
        assert ok, f"row {i}: donor breaks a rule"
        assert dy[i] in {int(don.y[j]) for j in ok} and dsub[i] in {don.subject[j] for j in ok}
    assert avail[3:].mean() > 0.8                                       # most rows do find a donor


def test_deterministic_and_ops_differ():
    tgt, don = setup()
    a = CrossPersonBank(tgt, don).apply("x_swap")
    b = CrossPersonBank(tgt, don).apply("x_swap")
    assert all(np.array_equal(u, v) for u, v in zip(a[:3], b[:3]))
    c = CrossPersonBank(tgt, don).apply("x_swap_same")
    both = a[1] & c[1]
    assert (a[2][both] != c[2][both]).all() if both.any() else True    # different vs same label


def test_self_pool_never_same_person():
    r = np.random.default_rng(3)
    n = 50
    b = fake_bank(r.choice([1, 2, 3, 4], n), ["PD"] * n, r.integers(0, 3, n), [T] * n, 0, 4)
    xn, avail, dy, dsub = CrossPersonBank(b, b).apply("x_swap")
    assert avail.any()
    assert all(dsub[i] != b.subject[i] for i in np.flatnonzero(avail))


def test_shared_people_refused():
    tgt, don = setup()
    don.subject[0] = 1
    with pytest.raises(RuntimeError):
        CrossPersonBank(tgt, don)
    with pytest.raises(ValueError):
        CrossPersonBank(*setup()).apply("s_swap")


# ---------------------------------------------------------------- real data, fold 0
def _have(dname):
    p = {"d1v2": "data/processed/utd_mhad_v1.npz", "d2v": "data/processed/mmact_sensor_v1.npz",
         "d3": "data/processed/weargait_v1.npz"}[dname]
    return (ROOT / p).exists()


@pytest.mark.parametrize("dname", ["d1v2", "d2v", "d3"])
def test_real_fold0(dname):
    if not _have(dname):
        pytest.skip(f"{dname} data not built")
    import cert_conditions as CC
    from cert_signals import CFG
    from eval_operators import dataset_cls
    from trustmi.operators import OperatorBank
    from trustmi.xswap import donor_part
    C = CFG[dname]
    attack = C.get("attack", C["sensors"])
    DS = dataset_cls(dname)
    tr, te = DS(0, "train"), DS(0, "test")
    conds, gidx = CC.build_xswap_conditions(dname, te, tr, 0, attack)
    assert set(conds) == {"clean"} | {f"{op}:{s}" for op in XOPS for s in attack}
    assert np.array_equal(gidx, np.asarray(te.idx))
    y = np.asarray(te.y).astype(int)
    pool = te if donor_part(dname) == "test" else DS(0, "val")
    tr_people = set(np.unique(np.asarray(tr.subject)))
    for sen in attack:
        clean = np.asarray(te.x[sen], dtype=np.float32)
        tb = OperatorBank(dname, sen, te, tr, 0)
        db = tb if pool is te else OperatorBank(dname, sen, pool, tr, 0)
        for op in XOPS:
            repl, dy, avail, att = conds[f"{op}:{sen}"]
            assert list(repl) == [sen] and att == sen                  # only this sensor changes
            xn = repl[sen]
            assert xn.shape == clean.shape and xn.dtype == np.float32
            assert np.array_equal(xn[~avail], clean[~avail])
            assert ((dy[avail] == y[avail]) if op == "x_swap_same" else (dy[avail] != y[avail])).all()
            _, a2, _, dsub = CrossPersonBank(tb, db).apply(op)          # same draw: donor people
            assert np.array_equal(a2, avail)
            people = set(dsub[avail].tolist())
            assert not people & tr_people                               # never a training person
            assert all(dsub[i] != np.asarray(te.subject)[i] for i in np.flatnonzero(avail))
            if pool is not te:
                assert people <= set(np.unique(np.asarray(pool.subject)).tolist())
            print(f"{dname} {op}:{sen} available {avail.mean():.3f}")
    conds2, _ = CC.build_xswap_conditions(dname, te, tr, 0, attack)     # deterministic
    for k in conds:
        assert np.array_equal(conds[k][1], conds2[k][1]) and np.array_equal(conds[k][2], conds2[k][2])
        for s in conds[k][0]:
            assert np.array_equal(conds[k][0][s], conds2[k][0][s])
