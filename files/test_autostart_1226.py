"""Autostart after a reboot (bot-autostart-1226-spec.md)."""
import json
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "autostart_bot.ps1"
REPO = r"D:\Projects\claude_crypto_bot"
GPT = r"D:\Projects\gpt_crypto_bot"


def plan(procs):
    """Get-AutostartPlan on an injected process list."""
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "p.json"
        f.write_text(json.dumps(procs), encoding="utf-8")
        cmd = (f". '{SCRIPT}' -LibOnly; $j = Get-Content -Raw '{f}' | ConvertFrom-Json; $p = @($j | ForEach-Object {{ $_ }}); "
               f"(Get-AutostartPlan -Processes $p -Root '{REPO}') -join ','")
        r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", cmd],
                           capture_output=True, text=True, errors="replace", timeout=60)
    assert r.returncode == 0, r.stderr
    return [x for x in r.stdout.strip().split(",") if x]


def proc(root, script, name="python.exe"):
    return {"ProcessId": 1, "Name": name,
            "CommandLine": f'"{root}\\pyembed\\python.exe"  "{root}\\files\\{script}"'}


class TestPlan(unittest.TestCase):
    def test_nothing_running_starts_both(self):
        self.assertEqual(plan([]), ["bot", "rl_worker"])

    def test_running_components_are_left_alone(self):
        self.assertEqual(plan([proc(REPO, "bot.py"), proc(REPO, "rl_headless_worker.py")]), [])
        self.assertEqual(plan([proc(REPO, "bot.py")]), ["rl_worker"])

    def test_the_other_bot_is_not_ours(self):
        self.assertEqual(plan([proc(GPT, "bot.py"), proc(GPT, "rl_headless_worker.py")]), ["bot", "rl_worker"])

    def test_similar_script_names_and_shells_do_not_count(self):
        self.assertEqual(plan([proc(REPO, "test_bot.py"), proc(REPO, "bot.py", name="cmd.exe")]),
                         ["bot", "rl_worker"])


class TestScript(unittest.TestCase):
    def setUp(self):
        self.src = SCRIPT.read_text(encoding="ascii")          # ASCII-only: Windows PowerShell reads it as cp1251
        self.code = "\n".join(l for l in self.src.splitlines() if not l.lstrip().startswith("#"))

    def test_never_kills_and_never_shows_the_token(self):
        self.assertNotRegex(self.code, r"(?i)stop-process|taskkill|\.Kill\(")
        self.assertNotRegex(self.code, r"(?i)token")

    def test_processes_are_checked_again_after_the_network_wait(self):
        main = self.code[self.code.index("if ($LibOnly)"):]
        wait = main.index("Wait-Network")
        self.assertIn("Get-Plan", main[wait:])

    def test_stale_pid_files_are_removed_and_wmi_is_used(self):
        for s in ("bot_bg.json", "rl_worker_bg.json", "Win32_Process", "start_bot_detached.ps1",
                  "start_rl_worker_bg.ps1", "bot_stderr.before_autostart.log"):
            self.assertIn(s, self.code)

    def test_dry_run_changes_nothing(self):
        r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(SCRIPT), "-DryRun"],
                           capture_output=True, text=True, errors="replace", timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertRegex(r.stdout, r"plan: ")

    def test_documented(self):
        for doc in ("CLAUDE.md", "PROJECT_CONTEXT.md"):
            self.assertIn("CryptoBot_BotAutostart", (ROOT / doc).read_text(encoding="utf-8"), doc)


if __name__ == "__main__":
    unittest.main()
