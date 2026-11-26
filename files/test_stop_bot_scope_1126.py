"""stop_bot_bg.ps1 stops the bot only (stop-bot-scope-1126-spec.md). Written before the change.
Static checks only: a test must never enumerate or stop processes."""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "stop_bot_bg.ps1"


def ps_literal(name):
    """Value of a single-quoted PowerShell assignment `$Name = '...'` ('' is an escaped quote)."""
    m = re.search(r"^\$%s\s*=\s*'((?:[^']|'')*)'" % re.escape(name), SCRIPT.read_text(encoding="utf-8"), re.M)
    if not m:
        raise AssertionError("$%s not found in stop_bot_bg.ps1" % name)
    return m.group(1).replace("''", "'")


PY = r'"D:\Projects\claude_crypto_bot\pyembed\python.exe"'


class TestScope(unittest.TestCase):
    src = SCRIPT.read_text(encoding="utf-8")

    def test_no_blanket_stop(self):
        self.assertNotRegex(self.src, r"Where-Object\s*\{\s*\$_\.Path\s*-eq\s*\$python\s*\}")
        self.assertNotRegex(self.src, r"Get-Process\s+python")

    def test_every_stop_is_guarded(self):
        n_stop = len(re.findall(r"Stop-Process", self.src))
        self.assertGreaterEqual(n_stop, 1)
        # stops happen only inside the two guarded helpers
        self.assertIn("function Stop-IfBot", self.src)
        self.assertIn("function Stop-IfWrapper", self.src)
        self.assertEqual(n_stop, len(re.findall(r"Stop-Process -Id \$id", self.src)))

    def test_pid_file_pids_are_checked(self):
        self.assertRegex(self.src, r"Stop-IfBot\s+\(?\s*\$state\.python_pid")
        self.assertRegex(self.src, r"Stop-IfWrapper\s+\(?\s*\$state\.wrapper_pid")
        self.assertIn("bot_bg_runner.cmd", self.src)


class TestPattern(unittest.TestCase):
    def setUp(self):
        self.bot = re.compile(ps_literal("BotCmdPattern"), re.I)
        self.excl = re.compile(ps_literal("ExcludePattern"), re.I)

    def is_bot(self, cmd):
        return bool(self.bot.search(cmd)) and not self.excl.search(cmd)

    def test_matches_the_bot(self):
        for cmd in (PY + r' "D:\Projects\claude_crypto_bot\files\bot.py"',
                    r"D:\Projects\claude_crypto_bot\pyembed\python.exe bot.py",
                    r"python.exe bot.py --debug",
                    PY + " D:/Projects/claude_crypto_bot/files/bot.py"):
            self.assertTrue(self.is_bot(cmd), cmd)

    def test_does_not_match_other_scripts(self):
        for cmd in (PY + r' "D:\Projects\claude_crypto_bot\files\rl_headless_worker.py"',
                    PY + r" D:\Projects\claude_crypto_bot\trader\executor.py step",
                    PY + r" D:\Projects\claude_crypto_bot\trader\fc_demo.py step",
                    PY + r" -m unittest test_bot",
                    PY + r" test_bot.py",
                    PY + r" bot_status.py",
                    PY + r" files\pipeline_run.py",
                    PY + r" bot.pyc"):
            self.assertFalse(self.is_bot(cmd), cmd)

    def test_never_the_gpt_bot(self):
        self.assertFalse(self.is_bot(r'"C:\Python\python.exe" "D:\Projects\gpt_crypto_bot\bot.py"'))
        self.assertFalse(self.is_bot(PY + r' "D:\Projects\gpt_crypto_bot\files\bot.py"'))


class TestDocs(unittest.TestCase):
    def test_documented(self):
        spec = (ROOT / "docs/specs/features/stop-bot-scope-1126-spec.md").read_text(encoding="utf-8")
        self.assertIn("stop-bot-scope-1126", spec)
        for f in ("CLAUDE.md", "PROJECT_CONTEXT.md"):
            txt = (ROOT / f).read_text(encoding="utf-8")
            line = next(l for l in txt.splitlines() if l.startswith("stop_bot_bg.ps1"))
            self.assertIn("bot.py", line, f)


if __name__ == "__main__":
    unittest.main(verbosity=2)
