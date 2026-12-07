import os
import tempfile
import textwrap
import threading
import time
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

import e3d_qwen_scheduler as S


def write_cfg(d, body, state=None):
    p = Path(d) / "windows.toml"
    head = f'[scheduler]\nstate_dir = "{state or Path(d) / "state"}"\nhealth_wait_seconds = 1\ntick_seconds = 1\nmaintenance_poll_seconds = 1\n'
    p.write_text(head + textwrap.dedent(body))
    return p


# The original bash runner's selection chain, copied as the reference to prove equivalence.
def bash_reference(now):
    h, m = now.hour, now.minute
    if m < 16 and h % 6 == 0:
        return "trading"
    elif h == 7 and m < 34:
        return "corp-discovery"
    elif m < 34:
        return "maps"
    elif m < 58:
        return "story"
    return None


ORIGINAL_SCHEDULE = """
[[window]]
name = "trading"
hours = [0, 6, 12, 18]
minutes = [0, 16]
command = ["true"]
[[window]]
name = "corp-discovery"
hours = [7]
minutes = [0, 34]
command = ["true"]
[[window]]
name = "maps"
minutes = [0, 34]
command = ["true"]
[[window]]
name = "story"
minutes = [34, 58]
command = ["true"]
[[window]]
name = "corp-fitsignal"
exclusive = false
every_minutes = 15
command = ["true"]
"""


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.settings, self.windows = S.load_config(write_cfg(self.tmp.name, ORIGINAL_SCHEDULE))

    def test_matches_original_bash_chain_for_every_minute_of_a_day(self):
        for h in range(24):
            for m in range(60):
                now = datetime(2026, 12, 6, h, m)
                _, owner, _ = S.select(self.windows, now)
                self.assertEqual(owner.name if owner else None, bash_reference(now), f"{h:02d}:{m:02d}")

    def test_fitsignal_is_background_every_minute(self):
        for m in (0, 17, 59):
            bg, _, _ = S.select(self.windows, datetime(2026, 12, 6, 9, m))
            self.assertEqual([w.name for w in bg], ["corp-fitsignal"])

    def test_keys_have_the_bash_runner_format(self):
        by = {w.name: w for w in self.windows}
        self.assertEqual(S.run_key(by["maps"], datetime(2026, 12, 6, 19, 5)), "2026120619-maps")
        self.assertEqual(S.run_key(by["corp-fitsignal"], datetime(2026, 12, 6, 19, 40)), "2026120619-corp-fitsignal-b2")

    def test_shadowed_windows_are_reported(self):
        _, owner, shadowed = S.select(self.windows, datetime(2026, 12, 6, 6, 10))
        self.assertEqual(owner.name, "trading")
        self.assertEqual([w.name for w in shadowed], ["maps"])

    def test_no_fallthrough_when_owner_already_ran(self):
        state = S.State(Path(self.tmp.name) / "s", 96)
        now = datetime(2026, 12, 6, 10, 5)
        state.add(S.run_key(self.windows[2], now))           # maps already ran this hour
        ran = S.tick(self.settings, self.windows, now, state, threading.Event())
        self.assertEqual([r[0] for r in ran if r[0] != "corp-fitsignal"], [])


class ConfigTests(unittest.TestCase):
    def load(self, body):
        with tempfile.TemporaryDirectory() as d:
            return S.load_config(write_cfg(d, body))

    def assertRejects(self, body, fragment):
        with self.assertRaises(S.ConfigError) as cm:
            self.load(body)
        self.assertIn(fragment, str(cm.exception))

    def test_rejects_bad_configs(self):
        self.assertRejects('[[window]]\nname = "Bad Name"\ncommand = ["x"]\n', "name must match")
        self.assertRejects('[[window]]\nname = "a"\ncommand = "echo hi"\n', "list of strings")
        self.assertRejects('[[window]]\nname = "a"\ncommand = ["x"]\nminutes = [30, 10]\n', "minutes must be")
        self.assertRejects('[[window]]\nname = "a"\ncommand = ["x"]\nhours = [24]\n', "hours must be")
        self.assertRejects('[[window]]\nname = "a"\ncommand = ["x"]\ntypo_key = 1\n', "unknown key")
        self.assertRejects('[[window]]\nname = "a"\ncommand = ["x"]\n[[window]]\nname = "a"\ncommand = ["x"]\n', "duplicate")
        self.assertRejects('[[window]]\nname = "a"\ncommand = ["x"]\nevery_minutes = 0\n', "every_minutes")

    def test_missing_file_is_a_config_error(self):
        with self.assertRaises(S.ConfigError):
            S.load_config("/nonexistent/windows.toml")

    def test_example_config_is_valid(self):
        example = Path(__file__).resolve().parent.parent / "scheduler" / "windows.example.toml"
        with mock.patch.dict(os.environ, {"E3D_QWEN_HOME": "/tmp/e3d-qwen-test"}):
            settings, windows = S.load_config(example)
        self.assertEqual([w.name for w in windows if not w.exclusive], ["corp-fitsignal"])
        self.assertIn("trade", [w.name for w in windows])

    def test_env_file_parsing_has_no_shell_expansion(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.env"
            p.write_text('# c\nexport A=1\nB="two words"\nC=\'q\'\nD=$(touch pwned)\n\nnovalue\n')
            self.assertEqual(S.load_env_file(str(p)), {"A": "1", "B": "two words", "C": "q", "D": "$(touch pwned)"})
            self.assertFalse((Path(d) / "pwned").exists())


class RunTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)

    def cfg(self, body):
        return S.load_config(write_cfg(self.d, body))

    def test_runs_once_per_hour_with_marker_present_during_run_and_removed_after(self):
        settings, windows = self.cfg(f'''
            [[window]]
            name = "job"
            wait_for_health = false
            command = ["bash", "-c", "cat {settings_marker(self.d)} > {self.d}/seen; echo x >> {self.d}/runs"]
            ''')
        state = S.State(settings.state_file, 96)
        now = datetime(2026, 12, 6, 10, 5)
        first = S.tick(settings, windows, now, state, threading.Event())
        second = S.tick(settings, windows, now.replace(minute=40), state, threading.Event())
        self.assertEqual(first, [("job", 0, "ok")])
        self.assertEqual(second, [])
        self.assertEqual((self.d / "runs").read_text().count("x"), 1)
        pid, name, _ = (self.d / "seen").read_text().split()       # format the training script reads
        self.assertEqual((int(pid), name), (os.getpid(), "job"))
        self.assertFalse(settings.active_marker.exists())
        self.assertIn("2026120610-job", settings.state_file.read_text())

    def test_failure_is_recorded_so_it_does_not_retry_this_hour(self):
        settings, windows = self.cfg('[[window]]\nname = "bad"\nwait_for_health = false\ncommand = ["false"]\n')
        state = S.State(settings.state_file, 96)
        now = datetime(2026, 12, 6, 10, 5)
        self.assertEqual(S.tick(settings, windows, now, state, threading.Event()), [("bad", 1, "failed")])
        self.assertEqual(S.tick(settings, windows, now, state, threading.Event()), [])

    def test_missing_command_fails_cleanly(self):
        settings, windows = self.cfg('[[window]]\nname = "nope"\nwait_for_health = false\ncommand = ["/no/such/binary"]\n')
        res = S.tick(settings, windows, datetime(2026, 12, 6, 10, 5), S.State(settings.state_file, 96), threading.Event())
        self.assertEqual(res, [("nope", 127, "failed")])
        self.assertFalse(settings.active_marker.exists())

    def test_timeout_kills_the_whole_process_group(self):
        settings, windows = self.cfg(f'''
            [[window]]
            name = "slow"
            wait_for_health = false
            timeout_minutes = 0.02
            command = ["bash", "-c", "sleep 30 & echo $! > {self.d}/child; wait"]
            ''')
        t0 = time.monotonic()
        res = S.tick(settings, windows, datetime(2026, 12, 6, 10, 5), S.State(settings.state_file, 96), threading.Event())
        self.assertEqual(res[0][0::2], ("slow", "timeout"))
        self.assertLess(time.monotonic() - t0, 15)
        child = int((self.d / "child").read_text())
        time.sleep(0.3)
        with self.assertRaises(ProcessLookupError):
            os.kill(child, 0)

    def test_interrupted_window_is_not_recorded(self):
        settings, windows = self.cfg('[[window]]\nname = "long"\nwait_for_health = false\ncommand = ["sleep", "30"]\n')
        state, stop = S.State(settings.state_file, 96), threading.Event()
        threading.Timer(1.5, stop.set).start()
        res = S.tick(settings, windows, datetime(2026, 12, 6, 10, 5), state, stop)
        self.assertEqual(res[0][2], "stopped")
        self.assertFalse(state.has("2026120610-long"))

    def test_env_cwd_and_expansion(self):
        (self.d / "work").mkdir()
        (self.d / "e.env").write_text("FROM_FILE=file\n")
        settings, windows = self.cfg(f'''
            [[window]]
            name = "envjob"
            wait_for_health = false
            cwd = "{self.d}/work"
            env_file = "{self.d}/e.env"
            command = ["bash", "-c", "echo $FROM_FILE $FROM_TOML $(pwd -P | xargs basename) > {self.d}/out"]
            [window.env]
            FROM_TOML = "${{FROM_FILE}}-x"
            ''')
        S.tick(settings, windows, datetime(2026, 12, 6, 10, 5), S.State(settings.state_file, 96), threading.Event())
        self.assertEqual((self.d / "out").read_text().strip(), "file file-x work")

    def test_state_history_is_trimmed(self):
        st = S.State(self.d / "h.state", 3)
        for i in range(6):
            st.add(f"k{i}")
        self.assertEqual(S.State(self.d / "h.state", 3).keys, ["k3", "k4", "k5"])

    def test_maintenance_flag_blocks_new_windows_until_removed(self):
        settings, windows = self.cfg(f'''
            [[window]]
            name = "job"
            wait_for_health = false
            command = ["bash", "-c", "echo ran >> {self.d}/runs"]
            ''')
        settings.state_dir.mkdir(parents=True, exist_ok=True)
        settings.maintenance_flag.write_text("test")
        stop = threading.Event()
        t = threading.Thread(target=S.run_loop, args=(settings, windows, stop))
        t.start()
        time.sleep(2.5)
        self.assertFalse((self.d / "runs").exists(), "ran during MAINTENANCE")
        settings.maintenance_flag.unlink()
        for _ in range(60):
            if (self.d / "runs").exists():
                break
            time.sleep(0.25)
        stop.set()
        t.join(timeout=15)
        self.assertTrue((self.d / "runs").exists(), "did not resume after MAINTENANCE removed")
        self.assertFalse(t.is_alive())


def settings_marker(d):
    return Path(d) / "state" / "WINDOW_ACTIVE"


if __name__ == "__main__":
    unittest.main()
