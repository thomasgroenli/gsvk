"""Seeded differential stress test: gsvk on the device vs a numpy mirror.

Interleaves write, zero, copy_, encode, histogram, permute / unpermute,
apply (fwd/adj, accumulate/overwrite, ndim 1-3, negative strides and
tables, call periods 1-5), free (plus use of a freed tensor), in-place
coefficient / table / knot rewrites, coefficient-tensor swaps, stride
mutation and gsvk.wait_idle(). Every numpy() read is compared with the
host mirror, which is updated through gsvk.reference.

Caches that key on tensor identity (recordings, validated calls, the
concat buffer) must invalidate on exactly these mutations, so this is the
gate for any change to them.

The unit test runs $GSVK_STRESS_SEEDS seeds (default 2) of
$GSVK_STRESS_OPS ops (default 300; gates use 4 x 1500). For long runs:

    python -m tests.test_stress --seed 3 --ops 5000 [--keep-going]
"""

from __future__ import annotations

import argparse
import inspect
import os
import sys
import unittest
from collections import Counter, deque

import numpy as np

import gsvk
from gsvk import reference as ref
from tests.common import device_under_test, oracle_encode

TOL = 2e-4
F32 = np.float32
N_BIG = 20000
READ_EVERY = 0.04
OPS = (('write_x', 2), ('encode', 5), ('histogram', 4), ('permute', 4), ('unpermute', 3),
       ('permute_dual', 3), ('apply_episode', 12), ('zero', 3), ('copy', 3), ('write', 2),
       ('free', 1.5), ('mutation', 3), ('wait_idle', 0.7), ('kv_write', 1))


class Mismatch(AssertionError):
    pass


class Stress:
    """Owns the mirror (uid -> numpy array), the rng and the op history."""

    def __init__(self, dev, seed: int, keep_going: bool = False):
        self.dev, self.keep_going = dev, keep_going
        self.rng = np.random.default_rng(seed)
        self.M: dict[int, np.ndarray] = {}
        self.hist: deque = deque(maxlen=40)
        self.counts: Counter = Counter()
        self.max_err = 0.0
        self.failures: list[str] = []
        self.has_accumulate = 'accumulate' in inspect.signature(gsvk.apply).parameters

    def T(self, a, dtype=None):
        a = np.asarray(a)
        t = self.dev.tensor(a, dtype)
        self.M[t.uid] = np.array(a, dtype=t.dtype)
        return t

    def Z(self, shape, dtype=F32):
        t = self.dev.zeros(shape, dtype)
        self.M[t.uid] = np.zeros(shape, dtype)
        return t

    def fail(self, msg: str) -> None:
        msg += '\n  history tail:\n    ' + '\n    '.join(list(self.hist)[-15:])
        self.failures.append(msg)
        if not self.keep_going:
            raise Mismatch(msg)

    def check(self, t, what: str) -> None:
        self.counts['read'] += 1
        got, want = t.numpy(), self.M[t.uid]
        if got.dtype == gsvk.ENCODED:   # the interval exactly, the fraction as a float
            if not np.array_equal(got['interval'], want['interval']):
                self.fail(f'MISMATCH on {what} {t.shape} intervals (op #{self.counts.total()})')
            got, want = got['frac'], want['frac']
        if got.dtype.kind == 'i':
            ok = np.array_equal(got, want)
            err = 0.0 if ok else float(np.abs(got.astype(np.int64) - want).max())
        else:
            scale = max(float(np.abs(want).max()), 1.0)
            err = float(np.nanmax(np.abs(got - want))) / scale if got.size else 0.0
            ok = err <= TOL and np.array_equal(np.isnan(got), np.isnan(want))
            self.max_err = max(self.max_err, err)
        if not ok:
            self.fail(f'MISMATCH on {what} {t.shape} err={err:.3e} (op #{self.counts.total()})')

    def run(self, n_ops: int) -> None:
        rng = self.rng
        probs = [Problem(self, nd) for nd in (1, 2, 3)]
        names = [o for o, _ in OPS]
        w = np.array([x for _, x in OPS], float)
        w /= w.sum()
        for _ in range(n_ops):
            p = probs[int(rng.integers(3))]
            if rng.random() < READ_EVERY:
                p.op_read()
                self.hist.append(f'nd{p.ndim} read')
                continue
            op = names[int(rng.choice(len(names), p=w))]
            self.counts[op] += 1
            if op == 'wait_idle':
                gsvk.wait_idle()
            elif op == 'mutation':
                p.random_mutation()
            else:
                getattr(p, 'op_' + op)()
            self.hist.append(f'nd{p.ndim} {op}')
        for p in probs:
            p.check_all()


class Problem:
    """One ndim's worth of tensors and their mirrors."""

    def __init__(self, s: Stress, ndim: int):
        self.s, self.ndim, rng = s, ndim, s.rng
        self.ext = {1: [40], 2: [8, 6], 3: [5, 4, 3]}[ndim]
        self.B = int(np.prod(self.ext))
        self.n = {1: 32, 2: 40, 3: 48}[ndim]
        self.order = 4 if ndim < 3 else 3
        self.nch = [1, 3, 4][ndim - 1]
        kvs = []
        for e in self.ext:  # well-separated knots
            kv = np.linspace(0, 4, e + 1).astype(F32) + F32(rng.uniform(-2, 2))
            kvs.append(np.sort(kv + rng.uniform(0, 0.01, e + 1).astype(F32)))
        self.axes = [gsvk.Axis(s.T(kv)) for kv in kvs]
        self.xw = s.T(self.centers())
        self.xe = s.Z((self.n, ndim), gsvk.ENCODED)
        # extra encode pairs: more encode signatures than ring slots (evictions)
        self.xw_alt = [s.T(self.centers()) for _ in range(2)]
        self.xe_alt = [s.Z((self.n, ndim), gsvk.ENCODED) for _ in range(2)]
        self.xs = s.Z((self.n, ndim), gsvk.ENCODED)
        self.si = s.Z((self.n,), np.int32)
        self.bo = s.Z((self.B + 1,), np.int32)
        self.tpb = [self.new_basis(d) for d in range(ndim)]
        self.alt = [s.T(self.rand_coef(d)) for d in range(ndim)]  # swap-in / copy sources
        shp = tuple(self.ext) + (self.nch,)
        self.P = [s.T(rng.standard_normal(shp).astype(F32)) for _ in range(2)]
        self.Pa = [s.Z(shp) for _ in range(2)]
        self.D = [s.T(rng.standard_normal((self.n, self.nch)).astype(F32)) for _ in range(4)]
        self.xr = s.T(self.rand_x(self.n))
        self.xbig = s.T(self.rand_x(N_BIG))
        self.Dbig = [s.T(rng.standard_normal((N_BIG, self.nch)).astype(F32)) for _ in range(2)]

    def rand_coef(self, d):
        return (self.s.rng.standard_normal((self.ext[d], self.order, self.order)) * 0.5).astype(F32)

    def new_basis(self, d):
        s, rng = self.s, self.s.rng
        table = None
        if rng.random() < 0.3:
            table = rng.integers(-2, 3, (int(rng.integers(1, 3)), self.order)).astype(np.int32)
        b = gsvk.upload_basis(s.dev, self.rand_coef(d), int(rng.choice([1, 1, 2, -1])), table)
        s.M[b.coefficients.uid] = b.coefficients.numpy()  # upload_basis bypasses T()
        if b.table.uid not in s.M:
            s.M[b.table.uid] = b.table.numpy()
        return b

    def rand_x(self, n):
        return gsvk.pack_encoded(np.stack([self.s.rng.uniform(0, e, n) for e in self.ext], 1))

    def centers(self):
        """Unique buckets, samples at interval centres: a deterministic sort order."""
        flat = self.s.rng.choice(self.B, self.n, replace=False)
        idx = np.unravel_index(flat, self.ext)
        cols = []
        for d, a in enumerate(self.axes):
            kv = self.s.M[a.kv.uid]
            cols.append(0.5 * (kv[idx[d]] + kv[idx[d] + 1]))
        return np.stack(cols, 1).astype(F32)

    def kvs(self):
        return [self.s.M[a.kv.uid] for a in self.axes]

    # ---- ops -------------------------------------------------------------------

    def op_write_x(self):
        a = self.centers()
        self.xw.write(a)
        self.s.M[self.xw.uid] = a

    def op_kv_write(self):
        s = self.s
        a = self.axes[int(s.rng.integers(self.ndim))]
        new = (np.linspace(0, 4, a.kv.shape[0]) + s.rng.uniform(-3, 3)).astype(F32)
        a.kv.write(new)
        s.M[a.kv.uid] = new
        # xw now refers to the old knots; re-centre it so the sort stays deterministic
        self.op_write_x()
        for t in self.xw_alt:
            c = self.centers()
            t.write(c)
            s.M[t.uid] = c

    def op_encode(self):
        s = self.s
        gsvk.encode(self.axes, self.xw, self.xe)
        s.M[self.xe.uid] = oracle_encode(self.kvs(), s.M[self.xw.uid])
        if s.rng.random() < 0.5:   # side encodes with other tensor pairs
            for _ in range(int(s.rng.integers(1, 4))):
                w = [self.xw] + self.xw_alt
                a = w[int(s.rng.integers(len(w)))]
                b = self.xe_alt[int(s.rng.integers(len(self.xe_alt)))]
                gsvk.encode(self.axes, a, b)
                s.M[b.uid] = oracle_encode(self.kvs(), s.M[a.uid])
                s.counts['encode_side'] += 1
            if s.rng.random() < 0.3:
                s.check(self.xe_alt[int(s.rng.integers(2))], f'nd{self.ndim} xe_alt')

    def op_histogram(self):
        s = self.s
        gsvk.histogram(self.axes, self.xe, self.si, self.bo)
        keys = ref.bucket_keys(self.kvs(), s.M[self.xe.uid])
        order = np.argsort(keys, kind='stable').astype(np.int32)
        if len(np.unique(keys)) != len(keys):
            # Order within a bucket is unspecified: validate the GPU permutation
            # and adopt it.
            got = self.si.numpy()
            s.counts['read'] += 1
            if not (np.array_equal(np.sort(got), np.arange(self.n))
                    and np.all(np.diff(keys[got]) >= 0)):
                s.fail('MISMATCH histogram: invalid sort permutation')
            order = got
        s.M[self.si.uid] = order
        c = np.bincount(keys, minlength=self.B)
        s.M[self.bo.uid] = np.concatenate([[0], np.cumsum(c)]).astype(np.int32)

    def op_permute(self):
        gsvk.permute(self.xe, self.xs, self.si)
        self.s.M[self.xs.uid] = self.s.M[self.xe.uid][self.s.M[self.si.uid]]

    def op_unpermute(self):
        s = self.s
        a, b = s.rng.choice(len(self.D), 2, replace=False)
        if not np.array_equal(np.sort(s.M[self.si.uid]), np.arange(self.n)):
            s.counts['unpermute_skipped'] += 1   # a scatter with duplicate indices races
            return
        src, dst = self.D[a], self.D[b]
        gsvk.permute(src, dst, self.si, inverse=True)
        out = s.M[dst.uid].copy()
        out[s.M[self.si.uid]] = s.M[src.uid]
        s.M[dst.uid] = out

    def op_permute_dual(self):
        s = self.s
        a, b = s.rng.choice(len(self.D), 2, replace=False)
        gsvk.permute(self.D[a], self.D[b], self.si)
        s.M[self.D[b].uid] = s.M[self.D[a].uid][s.M[self.si.uid]]

    def call_spec(self):
        rng = self.s.rng
        big = rng.random() < 0.15
        adjoint = bool(rng.random() < 0.4)
        acc = bool(rng.random() < 0.7)
        if big:
            X, D = self.xbig, self.Dbig[int(rng.integers(len(self.Dbig)))]
        else:
            X = [self.xs, self.xe, self.xr][int(rng.integers(3))]
            D = self.D[int(rng.integers(len(self.D)))]
        P = (self.Pa if adjoint else self.P)[int(rng.integers(2))]
        return X, P, D, adjoint, acc

    def do_apply(self, spec):
        s = self.s
        X, P, D, adjoint, acc = spec
        out = P if adjoint else D
        if s.has_accumulate:
            gsvk.apply(self.tpb, X, P, D, adjoint=adjoint, accumulate=acc)
        else:
            if not acc:
                out.zero()
            gsvk.apply(self.tpb, X, P, D, adjoint=adjoint)
        p, d = s.M[P.uid].copy(), s.M[D.uid].copy()
        if not acc:
            (p if adjoint else d)[...] = 0
        ref.apply([s.M[b.coefficients.uid] for b in self.tpb], [b.stride for b in self.tpb],
                  [s.M[b.table.uid] for b in self.tpb], s.M[X.uid], p, d, adjoint)
        s.M[out.uid] = p if adjoint else d
        s.counts['apply_ad' if adjoint else 'apply_fw'] += 1

    def op_apply_episode(self):
        s = self.s
        period = int(s.rng.integers(1, 6))
        specs = [self.call_spec() for _ in range(period)]
        for _ in range(int(s.rng.integers(1, 5))):
            for spec in specs:
                self.do_apply(spec)
                s.hist.append(f'nd{self.ndim} apply adj={int(spec[3])} acc={int(spec[4])} '
                              f'X={spec[0].shape[0]}')
            if s.rng.random() < 0.3:
                self.random_mutation()
        s.counts[f'period{period}'] += 1

    def random_mutation(self):
        s, M = self.s, self.s.M
        k = s.rng.random()
        d = int(s.rng.integers(self.ndim))
        b = self.tpb[d]
        if k < 0.3:
            a = self.rand_coef(d)
            b.coefficients.write(a)
            M[b.coefficients.uid] = a
            s.hist.append(f'nd{self.ndim} coef_write d={d}')
        elif k < 0.45:
            b.coefficients.zero()
            M[b.coefficients.uid] = np.zeros_like(M[b.coefficients.uid])
            s.hist.append(f'nd{self.ndim} coef_zero d={d}')
        elif k < 0.6:
            src = self.alt[d]
            b.coefficients.copy_(src)
            M[b.coefficients.uid] = M[src.uid].copy()
            s.hist.append(f'nd{self.ndim} coef_copy d={d}')
        elif k < 0.7:
            b.coefficients, self.alt[d] = self.alt[d], b.coefficients
            s.hist.append(f'nd{self.ndim} coef_swap d={d}')
        elif k < 0.85:
            b.stride = int(s.rng.choice([1, 2, -1, 3]))
            s.hist.append(f'nd{self.ndim} stride d={d} -> {b.stride}')
        else:
            tb = b.table
            if M.get(tb.uid) is not None and tb is not gsvk.identity_table(s.dev, self.order):
                a = s.rng.integers(-2, 3, tb.shape).astype(np.int32)
                tb.write(a)
                M[tb.uid] = a
                s.hist.append(f'nd{self.ndim} table_write d={d}')
        s.counts['mutation'] += 1

    def pick_out(self):
        rng = self.s.rng
        pools = [self.D, self.P, self.Pa, self.Dbig]
        pool = pools[int(rng.integers(len(pools)))]
        return pool[int(rng.integers(len(pool)))]

    def op_zero(self):
        t = self.pick_out()
        t.zero()
        self.s.M[t.uid] = np.zeros_like(self.s.M[t.uid])

    def op_copy(self):
        s = self.s
        pool = self.D if s.rng.random() < 0.6 else self.Pa + self.P
        a, b = s.rng.choice(len(pool), 2, replace=False)
        pool[b].copy_(pool[a])
        s.M[pool[b].uid] = s.M[pool[a].uid].copy()

    def op_write(self):
        t = self.pick_out()
        a = self.s.rng.standard_normal(t.shape).astype(F32)
        t.write(a)
        self.s.M[t.uid] = a

    def op_free(self):
        s, M = self.s, self.s.M
        k = s.rng.random()
        if k < 0.4:
            i = int(s.rng.integers(len(self.D)))
            old = self.D[i]
            old.free()
            self.D[i] = s.T(s.rng.standard_normal(old.shape).astype(F32))
        elif k < 0.7:
            d = int(s.rng.integers(self.ndim))
            self.alt[d].free()
            self.alt[d] = s.T(self.rand_coef(d))
        else:
            # Free a live basis coefficient tensor, then try to use it.
            d = int(s.rng.integers(self.ndim))
            b = self.tpb[d]
            X, P, D = self.xr, self.P[0], self.D[0]
            gsvk.apply(self.tpb, X, P, D)   # warm any identity-keyed cache with it
            ref.apply([M[bb.coefficients.uid] for bb in self.tpb], [bb.stride for bb in self.tpb],
                      [M[bb.table.uid] for bb in self.tpb], M[X.uid], M[P.uid], M[D.uid])
            b.coefficients.free()
            try:
                gsvk.apply(self.tpb, X, P, D)
                s.fail('MISMATCH: apply with a freed coefficient tensor did not raise')
            except gsvk.InvalidError:
                s.counts['freed_rejected'] += 1
            b.coefficients = s.T(self.rand_coef(d))
        s.counts['free'] += 1

    def op_read(self):
        rng = self.s.rng
        pools = [self.D, self.P, self.Pa, self.Dbig, [self.xe, self.xs], [self.si, self.bo],
                 [b.coefficients for b in self.tpb]]
        pool = pools[int(rng.integers(len(pools)))]
        self.s.check(pool[int(rng.integers(len(pool)))], f'nd{self.ndim}')

    def check_all(self):
        for t in (self.D + self.P + self.Pa + self.Dbig + self.xe_alt
                  + [self.xe, self.xs, self.si, self.bo]):
            self.s.check(t, f'nd{self.ndim} final')


class StressDifferential(unittest.TestCase):
    def test_seeds(self):
        dev = device_under_test()
        if not gsvk.kernel.kernel_for(dev).encode_slots:
            self.skipTest('encode family needs VK_KHR_push_descriptor')
        n_ops = int(os.environ.get('GSVK_STRESS_OPS', '300'))
        for seed in range(int(os.environ.get('GSVK_STRESS_SEEDS', '2'))):
            with self.subTest(seed=seed):
                Stress(dev, seed).run(n_ops)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--seed', type=int, nargs='+', default=[0])
    ap.add_argument('--ops', type=int, default=3000)
    ap.add_argument('--keep-going', action='store_true')
    args = ap.parse_args()
    dev = device_under_test()
    bad = 0
    for seed in args.seed:
        s = Stress(dev, seed, args.keep_going)
        try:
            s.run(args.ops)
        except Mismatch as e:
            print(e)
        bad += len(s.failures)
        print(f'{dev.name}: seed={seed} ops={args.ops} reads={s.counts["read"]} '
              f'fails={len(s.failures)} max_rel_err={s.max_err:.2e}')
        print('  ops:', dict(sorted(s.counts.items())))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
