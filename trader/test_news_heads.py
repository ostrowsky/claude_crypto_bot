"""outside-sources-1225-spec.md section 8."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import news_heads as N            # noqa: E402
import outside as O               # noqa: E402


class TestHeads(unittest.TestCase):
    def test_names_are_whole_words(self):
        self.assertEqual(N.named("cardano-and-solana-launch"), {"ADA", "SOL"})
        self.assertEqual(N.named("consolidation-near-the-top"), set())
        self.assertEqual(N.named("bitcoin-cash-hard-fork"), {"BCH"})
        self.assertEqual(N.named("bitcoin-cash-overtakes-bitcoin"), {"BCH", "BTC"})
        self.assertEqual(N.named("ethereum-classic-attack"), {"ETC"})

    def test_cause_needs_event_and_no_price_word(self):
        self.assertTrue(N.is_cause("cardano-mainnet-launch"))
        self.assertFalse(N.is_cause("cardano-price-after-mainnet-launch"))
        self.assertFalse(N.is_cause("cardano-is-a-coin"))

    def test_tally_zero_days_repeats_and_range(self):
        p = [("a", 1, "2020-01-01T23:59:59", "Zcash-launches-x"), ("a", 1, "2020-01-01T23:59:59", "zcash-launches-x"), ("b", 1, "2020-01-03T00:00:00", "zcash-price"), ("b", 2, "2021-01-01T00:00:00", "zcash")]
        a, b = N.tally(p, ["2020-01-01", "2020-01-02", "2020-01-03"])
        self.assertEqual(a["ZEC"], {"2020-01-01": 1, "2020-01-02": 0, "2020-01-03": 1})
        self.assertEqual(sum(b["ZEC"].values()), 1)

    def test_every_watchlist_coin_has_words_or_is_known_missing(self):
        W = {s[:-4] for s in json.loads((Path(N.__file__).parents[1] / "files/watchlist.json").read_text(encoding="utf-8"))}
        self.assertEqual(W - set(N.WORDS), {"QI"})

    def test_count_feature(self):
        x = np.ones(300)
        x[200:203] = 6
        y = x.copy()
        y[203:] = 99
        z = O.feature(x, "count")
        np.testing.assert_array_equal(z[:203], O.feature(y, "count")[:203])
        self.assertAlmostEqual(z[202], 15 / 2)
        self.assertTrue(np.isnan(z[:89]).all() and np.isfinite(z[90:]).all())
        self.assertEqual(O.feature(np.zeros(300), "count")[250], 0)

    def test_candidates(self):
        self.assertEqual(O.NEWS_NAMES, ["NEWS|RAW", "NEWS|AHEAD", "CAUSE|AHEAD"])


if __name__ == "__main__":
    unittest.main()
