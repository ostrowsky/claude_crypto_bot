"""Pairs to USDT that are not coins: tokenized shares, stablecoins, fiat (leader-labels-coins-only-0102-spec.md).

They must not take places among the leaders of the day. The list only grows, because past days are ranked again every night.
Rollback: LABELS_COINS_ONLY_ENABLED = False.
"""
from __future__ import annotations

import contextlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import config                     # noqa: E402

SEED = HERE / "not_coins.json"
FILE = HERE.parent / ".runtime" / "universe" / "not_coins.json"
_off = 0


def _pairs(path: Path) -> set:
    try:
        return set(json.loads(path.read_text(encoding="utf-8"))["pairs"])
    except FileNotFoundError:
        return set()
    except (OSError, ValueError, KeyError, TypeError) as e:
        print(f"not_coins: {path.name} is not readable: {type(e).__name__}: {e}", file=sys.stderr)
        return set()


def _healed() -> set:
    try:
        return set(json.loads(FILE.read_text(encoding="utf-8")).get("coins_after_all", []))
    except (OSError, ValueError, AttributeError):
        return set()


def enabled() -> bool:
    return not _off and bool(getattr(config, "LABELS_COINS_ONLY_ENABLED", False))


def load() -> frozenset:
    """Empty when the rule is off. A core coin is never in it."""
    if not enabled():
        return frozenset()
    return frozenset((_pairs(SEED) | _pairs(FILE)) - _healed() - set(config.load_watchlist()))


@contextlib.contextmanager
def all_pairs():
    """The definition before 2027-01-02: every pair is ranked."""
    global _off
    _off += 1
    try:
        yield
    finally:
        _off -= 1


def remember(tagged, coins, now=None) -> None:
    """`tagged`: pairs that the exchange calls a share, a stablecoin or fiat today; `coins`: pairs that it calls coins."""
    tagged, coins = set(tagged), set(coins)
    old, healed = _pairs(FILE), _healed()
    pairs, after = (old | tagged) - coins, (healed | ((old | _pairs(SEED)) & coins)) - tagged
    if pairs == old and after == healed:
        return
    FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps({"at": int(time.time() * 1000) if now is None else now, "pairs": sorted(pairs), "coins_after_all": sorted(after)}), encoding="utf-8")
    os.replace(tmp, FILE)
