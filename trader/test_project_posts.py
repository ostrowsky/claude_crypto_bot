"""Tests of docs/specs/features/project-posts-1229-spec.md."""
import unittest

import numpy as np

import project_posts as O

DAY = O.DAY
PAGE = '''<div class="tgme_widget_message_wrap js-widget_message_wrap"><div class="tgme_widget_message" data-post="abc/41">
<div class="tgme_widget_message_text js-message_text" dir="auto">Mainnet &amp; bridge<br/>is <b>live</b></div>
<a class="tgme_widget_message_date" href="x"><time datetime="2021-03-01T10:00:00+00:00" class="time">10:00</time></a></div></div>
<div class="tgme_widget_message_wrap js-widget_message_wrap"><div class="tgme_widget_message" data-post="abc/42">
<a class="tgme_widget_message_date" href="x"><time datetime="2021-03-01T11:30:00+00:00" class="time">11:30</time></a></div></div>'''


class Page(unittest.TestCase):
    def test_number_time_text(self):
        a = O.parse(PAGE)
        self.assertEqual([x[0] for x in a], [41, 42])
        self.assertEqual(a[1][1] - a[0][1], 90 * 60_000)
        self.assertEqual(a[0][2], "Mainnet & bridge is live")
        self.assertEqual(a[1][2], "")


class Kinds(unittest.TestCase):
    def test_kinds(self):
        for t, k in (("XYZ is now listed on Coinbase Pro", "listing"), ("Mainnet 2.0 is live", "launch"), ("We raised $5M led by Fund", "money"),
                     ("We are thrilled to announce our partnership with Acme", "partner"), ("Staking rewards are here, join the airdrop", "programme"), ("Good morning everyone", "talk")):
            self.assertEqual(O.kind(t), k, t)


    def test_strong_is_rare_news_and_not_a_digest(self):
        for t in ("XYZ is now listed on Coinbase Pro", "Mainnet 2.0 is live", "We raised $5M led by Fund", "Token burn completed"):
            self.assertTrue(O.strong(t), t)
        for t in ("Our new wallet is live", "Last week in XYZ: mainnet upgrade is live", "Binance trading competition: XYZ trading, $100K", "Good morning", "x" * 220 + " mainnet is live"):
            self.assertFalse(O.strong(t), t)


class Window(unittest.TestCase):
    def test_nothing_after_the_close(self):
        p = np.array([0, 100 * DAY, 200 * DAY])
        self.assertTrue(O.has(p, 100 * DAY, 14))
        self.assertFalse(O.has(p, 100 * DAY - 1, 14))
        self.assertFalse(O.has(p, 114 * DAY + 1, 14))

    def test_no_feed_is_no_data(self):
        p = np.array([100 * DAY, 101 * DAY])
        self.assertFalse(O.covered(np.array([]), 100 * DAY))
        self.assertFalse(O.covered(p, 105 * DAY))
        self.assertTrue(O.covered(p, 120 * DAY))
        self.assertFalse(O.covered(p, 200 * DAY))


class Series(unittest.TestCase):
    def test_releases_stay_apart_and_cases_are_read(self):
        s = O.series({"posts": [[1, 5, "Mainnet is live", "c"], [2, 9, "hello", "c"]], "releases": [[7, "v1.0 mainnet", "r"]]})
        self.assertEqual((s["strong"].tolist(), s["post"].tolist(), s["release"].tolist()), ([5], [5, 9], [7]))
        self.assertEqual(O.cases("ROSE WRX alarm 1970-01-02 00:00 gain 5%\n  -1 h x\nFAILED CHR alarm 1970-01-01 01:00 gain 0%"), [("ROSE", "WRX", O.DAY), ("FAILED", "CHR", 3_600_000)])


class Difference(unittest.TestCase):
    def make(self, inside, between, seed=0):
        g = np.random.default_rng(seed)
        coin, month = np.repeat(np.arange(30), 80), g.integers(0, 24, 2400)
        rate = np.where(coin < 15, .2, .8)
        flag = g.random(2400) < rate
        y = g.random(2400) < .3 + inside * flag + between * (coin >= 15)
        return flag, y.astype(float), coin, month

    def test_planted_inside_coins(self):
        r = O.inside(*self.make(.12, 0))
        self.assertGreater(r["diff"], 6)
        self.assertGreater(r["p"], .95)

    def test_between_coins_is_not_an_effect(self):
        self.assertLess(abs(np.mean([O.inside(*self.make(0, .3, s))["diff"] for s in range(8)])), 2.5)


class Verdict(unittest.TestCase):
    def test_three_answers(self):
        r = {"diff": 5., "p": .9, "80": [1., 9.], "n": 300, "years": {2020: 1., 2021: 2.}, "luck": .9}
        self.assertEqual(O.verdict(r), "WORTH A TEST BY MONEY")
        for k, v in (("p", .7), ("n", 50), ("luck", .5), ("years", {2020: -1., 2021: 2.})):
            self.assertEqual(O.verdict({**r, k: v}), "NOT DECIDED")
        self.assertEqual(O.verdict({**r, "diff": 0., "p": .5, "80": [-4., 4.]}), "CLOSED")


if __name__ == "__main__":
    unittest.main()
