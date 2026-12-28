"""The leader-of-the-day message on the 93 coins and on every coin (all-spot-coins-1228-spec.md section 3). Research only.

  (from trader/) ../pyembed/python.exe -X utf8 leader_all_coins.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path("D:/Projects/claude_crypto_bot")
A, B, DAY = 1735689600000, 1793750400000, 86_400_000
STABLE = {"USDC", "FDUSD", "TUSD", "USDP", "DAI", "EUR", "EURI", "AEUR", "USDE", "XUSD", "BFUSD", "USD1", "USTC"}


def messages(R: np.ndarray, rank_max: int = 3, min_ret: float = .075, hold: int = 8, a_day: int = 3) -> list:
    """(bar, coin) of the messages of one day. R: coins x bars, return since the UTC open, nan = no candle."""
    v = np.where(np.isfinite(R), R, -9)
    ok = ((-v).argsort(0, kind="stable").argsort(0, kind="stable") < rank_max) & (v >= min_ret)
    run, out, seen = np.zeros(len(R), int), [], set()
    for b in range(R.shape[1] - 1):
        run = np.where(ok[:, b], run + 1, 0)
        for i in sorted(np.flatnonzero(run >= hold).tolist(), key=lambda i: -v[i, b]):
            if i not in seen and len(seen) < a_day:
                seen.add(i)
                out.append((b, i))
    return out


def main() -> None:
    core = set(json.loads((ROOT / "files/watchlist.json").read_text(encoding="utf-8")))
    nd = (B - A) // DAY
    names, C, O = [], [], []
    for f in sorted((ROOT / "trader/runtime/history").glob("*_15m.npz")):
        s = f.name[:-8]
        with np.load(f) as z:
            k = (z["t"] >= A) & (z["t"] < B)
            if s[:-4] in STABLE or k.sum() < 96:
                continue
            c, o = np.full(nd * 96, np.nan, np.float32), np.full(nd * 96, np.nan, np.float32)
            i = ((z["t"][k] - A) // 900_000).astype(int)
            c[i], o[i] = z["c"][k], z["o"][k]
        names.append(s), C.append(c.reshape(nd, 96)), O.append(o.reshape(nd, 96)[:, 0])
    C, O = np.array(C), np.array(O)
    R = C / O[:, :, None] - 1
    last = np.where(np.isfinite(R[:, :, 95]), R[:, :, 95], -9)
    for name, m in (("93 coins", np.array([s in core for s in names])), ("every coin", np.ones(len(names), bool))):
        rows = []
        for d in range(nd):
            mine = np.where(m, last[:, d], -9)
            top3, top20 = set(np.argsort(-mine)[:3]), set(np.argsort(-last[:, d])[:20])
            for b, i in messages(np.where(m[:, None], R[:, d], np.nan)):
                rows.append((d, i in top3, i in top20, C[i, d, 95] / C[i, d, b] - 1))
        x = np.array(rows, float)
        for y, q, n in (("2025", x[:, 0] < 365, 365), ("2026", x[:, 0] >= 365, nd - 365)):
            print(f"{name} {y}: {q.sum() / n:.2f} a day, top 3 {x[q, 1].mean():.2f}, global top 20 {x[q, 2].mean():.2f}, median to the close {100 * np.nanmedian(x[q, 3]):+.1f}%")


if __name__ == "__main__":
    main()
