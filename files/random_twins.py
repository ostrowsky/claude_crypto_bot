"""Trend signals against random coins bought at the same bars with the same exit (start-random-twins-1230-spec.md). Measurement only.

Reads the closed 4h candles of .runtime/trend/bars; decides nothing, sends nothing.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np

import trend_core as C

DRAWS, SEED, BEFORE, YOUNG, MIN_TURNOVER, WEEK = 100, 1230, 2600, 100 * C.BPD, 1_000_000.0, 7 * 86_400_000


class Table:
    """Results of exit B for any coin and purchase bar, minus an equal purchase of the core coins over the same hours."""

    def __init__(self, core, folder: Path, first_ms: int, min_turnover: float = MIN_TURNOVER):
        self.core, self.turn, self.s, self._r, self._pool = set(core), min_turnover, {}, {}, {}
        last = 0
        for f in sorted(Path(folder).glob("*USDT.npz")):
            with np.load(io.BytesIO(f.read_bytes())) as z:         # not held open: the live step replaces these files
                b = {k: z[k] for k in ("t", "o", "h", "l", "c", "q")}
            k = b["t"] >= first_ms - BEFORE * C.BAR_MS
            if not k.any():
                continue
            g = C.mend({x: v[k] for x, v in b.items()})[-1]        # a coin starts anew after a long gap, as in the live rule
            last = max(last, int(g["t"][-1]))
            if len(g["t"]) >= YOUNG:
                self.s[f.stem] = C.prepare(g)
        self.t0 = first_ms - BEFORE * C.BAR_MS
        n = (last - self.t0) // C.BAR_MS + 2
        names = [s for s in self.s if s in self.core]
        self.o = np.full((max(int(n), 1), len(names)), np.nan)      # opens; after the last bar its close
        for i, s in enumerate(names):
            g = self.s[s]
            k = ((g["t"] - self.t0) // C.BAR_MS).astype(int)
            self.o[k, i] = g["o"]
            self.o[k[-1] + 1, i] = g["c"][-1]

    def _at(self, coin: str, ms: int) -> int:
        """Place of the purchase bar if the coin could be bought then, else -1; reads nothing of that bar."""
        s = self.s.get(coin)
        if s is None:
            return -1
        e = int((ms - int(s["t"][0])) // C.BAR_MS)
        return e if 1 <= e < len(s["t"]) and e >= YOUNG and np.isfinite(s["sd"][e - 1]) and s["low"][e - 1] >= 0 else -1

    def pool(self, ms: int, outside: bool) -> list:
        k = (ms, bool(outside))
        if k not in self._pool:
            out = []
            for coin, s in self.s.items():
                e = self._at(coin, ms) if (coin not in self.core) == bool(outside) else -1
                if e > 0 and (not outside or s["q"][e - 20 * C.BPD:e].mean() * C.BPD >= self.turn):
                    out.append(coin)
            self._pool[k] = out
        return self._pool[k]

    def result(self, coin: str, ms: int):
        """(pp over the core coins, still held) or None."""
        if (coin, ms) not in self._r:
            e, r = self._at(coin, ms), None
            if e > 0:
                s = self.s[coin]
                x = C.exit_b(s, e)
                held = x["x"] < 0
                net, end = (x["last"], int(s["t"][-1]) + C.BAR_MS) if held else (x["net"], int(s["t"][x["x"]]))
                a, b = self.o[int((ms - self.t0) // C.BAR_MS)], self.o[int((end - self.t0) // C.BAR_MS)]
                k = np.isfinite(a) & np.isfinite(b)
                if k.any():
                    r = 100 * float(net - (b[k] / a[k] * C.KEEP - 1).mean()), held
            self._r[coin, ms] = r
        return self._r[coin, ms]


def weekly(v, weeks, seed: int = SEED, n: int = 4000) -> dict:
    """Mean over draws of whole weeks: its 80% interval, share above zero, and the true advantage shown with 80% chance at the 80% level."""
    v, (_, w) = np.asarray(v, float), np.unique(weeks, return_inverse=True)
    total, count = np.bincount(w, v), np.bincount(w)
    k = np.random.default_rng(seed).integers(0, len(total), (n, len(total)))
    m = total[k].sum(1) / count[k].sum(1)
    return {"edge80": [round(float(x), 3) for x in np.quantile(m, (.1, .9))], "p": round(float((m > 0).mean()), 3), "sees": round(1.683 * float(m.std()), 3)}


def compare(buys: list, core, folder: Path, draws: int = DRAWS, seed: int = SEED, min_turnover: float = MIN_TURNOVER):
    """buys = [(coin, ms of the purchase bar, outside)]. None if nothing can be compared yet."""
    if not buys:
        return None
    z = Table(core, folder, min(b[1] for b in buys), min_turnover)
    own = [(b, z.result(b[0], b[1])) for b in buys]
    own = [(b, r) for b, r in own if r is not None]
    if not own:
        return None
    groups: dict = {}
    for b, _ in own:
        groups[b[1], bool(b[2])] = groups.get((b[1], bool(b[2])), 0) + 1
    rng, total, count, all_ = np.random.default_rng(seed), np.zeros(draws), np.zeros(draws), {}
    for (ms, out), n in sorted(groups.items()):
        v = np.array([r[0] for r in (z.result(c, ms) for c in z.pool(ms, out)) if r is not None])
        all_[ms, out] = v.mean()                                    # never empty: the purchase itself was eligible or fell below the turnover
        for d in range(draws):
            q = rng.choice(v, min(n, len(v)), replace=False)
            total[d] += q.sum()
            count[d] += len(q)
    edge = [r[0] - all_[b[1], bool(b[2])] for b, r in own]
    mean, w = float(np.mean([r[0] for _, r in own])), total / count
    return {"n": len(own), "not_counted": len(buys) - len(own), "edge": round(float(np.mean(edge)), 3), **weekly(edge, [b[1] // WEEK for b, _ in own]),
            "held": sum(r[1] for _, r in own), "own": round(mean, 3), "mean": round(float(w.mean()), 3), "above": round(float((w < mean).mean()), 3)}
