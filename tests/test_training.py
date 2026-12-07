import json
import os
import stat
import tempfile
import textwrap
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

import example_extract as X
import run_training as R
import train_adapter as T

FAKE_LORA = """#!/bin/bash
# stand-in for mlx_lm.lora: `--config FILE [--test]`; loss comes from $FAKE_LOSS, failures from $FAKE_FAIL
cfg="$2"
if [[ "${3:-}" == "--test" ]]; then
  [[ "${FAKE_FAIL:-}" == "eval" ]] && exit 3
  echo "Iter 1: something"; echo "Test loss ${FAKE_LOSS:-1.000}, Test ppl 2.7"; exit 0
fi
[[ "${FAKE_FAIL:-}" == "train" ]] && exit 2
adapter=$(sed -n 's/^adapter_path: "\\(.*\\)"$/\\1/p' "$cfg")
mkdir -p "$adapter" && echo "weights for loss ${FAKE_LOSS:-1.000}" > "$adapter/adapters.safetensors"
"""


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)
        env = mock.patch.dict(os.environ, {"E3D_QWEN_HOME": str(self.d)})   # other test modules set it globally
        env.start()
        self.addCleanup(env.stop)
        fake = self.d / "fake_lora.sh"
        fake.write_text(FAKE_LORA)
        fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
        self.cfg = self.d / "training.toml"
        self.write_cfg()

    def write_cfg(self, extra_agent="", extra_training=""):
        self.cfg.write_text(textwrap.dedent(f'''
            [training]
            state_dir = "{self.d}/state"
            runs_log = "{self.d}/state/runs.jsonl"
            adapters_dir = "{self.d}/adapters"
            data_dir = "{self.d}/data"
            mlx_lora_command = ["{self.d}/fake_lora.sh"]
            drain_timeout_seconds = 3
            {extra_training}
            [[agent]]
            name = "scout"
            {extra_agent}
            '''))

    def load(self):
        s, agents = T.load_config(self.cfg)
        return s, agents[0]

    def put_data(self, n=20, real=None):
        data = self.d / "data" / "scout"
        data.mkdir(parents=True, exist_ok=True)
        (data / "train.jsonl").write_text('{"text":"x"}\n' * n)
        (data / "valid.jsonl").write_text('{"text":"x"}\n' * 2)
        (data / "test.jsonl").write_text('{"text":"x"}\n' * 2)
        if real is not None:
            (data / "label_dist.json").write_text(json.dumps({"real_count": real}))

    def runs(self):
        p = self.d / "state" / "runs.jsonl"
        return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []


class ConfigTests(Base):
    def test_defaults(self):
        s, a = self.load()
        self.assertEqual(a.adapter_name, "scout_v1")
        self.assertEqual((a.max_seq_length, a.rank, a.num_epochs), (2048, 8, 3))
        self.assertEqual(s.adapters_dir, self.d / "adapters")

    def test_rejects_bad_configs(self):
        for body, frag in [
            ('[[agent]]\nname = "Bad Name"\n', "name must match"),
            ('[[agent]]\nname = "a"\ntypo = 1\n', "unknown key"),
            ('[[agent]]\nname = "a"\n[[agent]]\nname = "a"\n', "duplicate"),
            ('[[agent]]\nname = "a"\nextract_command = "x y"\n', "list of strings"),
            ('[training]\nbogus = 1\n[[agent]]\nname = "a"\n', "unknown key"),
            ('[training]\nmlx_lora_command = []\n[[agent]]\nname = "a"\n', "non-empty"),
            ('[training]\n', "no [[agent]]"),
        ]:
            self.cfg.write_text(body)
            with self.assertRaises(T.ConfigError, msg=body) as cm:
                T.load_config(self.cfg)
            self.assertIn(frag, str(cm.exception))

    def test_example_config_is_valid(self):
        example = Path(__file__).resolve().parent.parent / "training" / "training.example.toml"
        s, agents = T.load_config(example)
        self.assertEqual([a.name for a in agents], ["scout", "maps"])
        self.assertEqual(agents[1].max_seq_length, 4096)

    def test_mlx_config_is_valid_yaml_shape(self):
        s, a = self.load()
        text = T.render_mlx_config(s, a, Path("/d/scout"), Path("/a/scout_v1.new"))
        self.assertIn('data: "/d/scout"', text)
        self.assertIn('adapter_path: "/a/scout_v1.new"', text)
        self.assertIn("learning_rate: 5e-06", text)
        self.assertIn("grad_checkpoint: true", text)
        self.assertIn("lora_parameters:\n  rank: 8", text)


class PieceTests(unittest.TestCase):
    def test_parse_eval_loss(self):
        self.assertEqual(T.parse_eval_loss("a\nTest loss 1.234, Test ppl 3.4\n"), 1.234)
        self.assertEqual(T.parse_eval_loss("test LOSS: 0.5"), 0.5)
        self.assertIsNone(T.parse_eval_loss("nothing here"))

    def test_regression_rule_is_five_percent(self):
        self.assertFalse(T.is_regression(1.05, 1.0, 0.05))
        self.assertTrue(T.is_regression(1.051, 1.0, 0.05))
        self.assertFalse(T.is_regression(None, 1.0, 0.05))
        self.assertFalse(T.is_regression(9.0, None, 0.05))

    def test_previous_ok_loss_ignores_rolled_back_and_other_agents(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "r.jsonl"
            rows = [
                {"agent": "scout", "status": "ok", "eval_loss": 1.0},
                {"agent": "scout", "status": "rolled_back", "eval_loss": 0.1},
                {"agent": "maps", "status": "ok", "eval_loss": 0.2},
                {"agent": "scout", "status": "ok", "eval_loss": None},
            ]
            p.write_text("garbage\n" + "".join(json.dumps(r) + "\n" for r in rows))
            self.assertEqual(T.previous_ok_loss(p, "scout"), 1.0)
            self.assertIsNone(T.previous_ok_loss(Path(d) / "missing", "scout"))


class TrainAgentTests(Base):
    def run_with(self, loss, **env):
        s, a = self.load()
        with mock.patch.dict(os.environ, {"FAKE_LOSS": str(loss), **env}):
            return T.train_agent(s, a, do_extract=False), s

    def test_first_run_promotes_and_logs(self):
        self.put_data(real=40)
        status, s = self.run_with(1.0)
        self.assertEqual(status, "ok")
        self.assertIn("loss 1.0", (s.adapters_dir / "scout_v1" / "adapters.safetensors").read_text())
        self.assertFalse((s.adapters_dir / "scout_v1.new").exists())
        (run,) = self.runs()
        self.assertEqual((run["agent"], run["status"], run["eval_loss"], run["real_count"], run["examples_train"]),
                         ("scout", "ok", 1.0, 40, 20))
        self.assertEqual(run["adapter_version"][:10], "scout_v1_2")
        self.assertEqual(list(s.state_dir.glob("*.staging.yaml")), [])

    def test_better_run_replaces_and_keeps_a_backup(self):
        self.put_data()
        self.run_with(1.0)
        status, s = self.run_with(0.9)
        self.assertEqual(status, "ok")
        self.assertIn("loss 0.9", (s.adapters_dir / "scout_v1" / "adapters.safetensors").read_text())
        backups = list(s.adapters_dir.glob("scout_v1_backup_*"))
        self.assertEqual(len(backups), 1)
        self.assertIn("loss 1.0", (backups[0] / "adapters.safetensors").read_text())

    def test_regression_rolls_back_and_leaves_live_adapter_alone(self):
        self.put_data()
        self.run_with(1.0)
        status, s = self.run_with(1.2)
        self.assertEqual(status, "rolled_back")
        self.assertIn("loss 1.0", (s.adapters_dir / "scout_v1" / "adapters.safetensors").read_text())
        self.assertFalse((s.adapters_dir / "scout_v1.new").exists())
        self.assertEqual(list(s.adapters_dir.glob("*backup*")), [])
        self.assertEqual([r["status"] for r in self.runs()], ["ok", "rolled_back"])

    def test_too_little_data_is_skipped_without_a_log_line(self):
        self.put_data(n=3)
        status, s = self.run_with(1.0)
        self.assertEqual(status, "skipped")
        self.assertEqual(self.runs(), [])
        self.assertFalse(s.adapters_dir.exists() and any(s.adapters_dir.iterdir()))

    def test_training_or_eval_crash_leaves_adapter_and_log_untouched(self):
        self.put_data()
        self.run_with(1.0)
        for stage in ("train", "eval"):
            status, s = self.run_with(0.5, FAKE_FAIL=stage)
            self.assertEqual(status, "failed", stage)
            self.assertIn("loss 1.0", (s.adapters_dir / "scout_v1" / "adapters.safetensors").read_text())
            self.assertFalse((s.adapters_dir / "scout_v1.new").exists())
        self.assertEqual(len(self.runs()), 1)

    def test_missing_trainer_binary_fails_cleanly(self):
        self.put_data()
        s, a = self.load()
        s.mlx_lora_command = ["/no/such/mlx"]
        self.assertEqual(T.train_agent(s, a, do_extract=False), "failed")

    def test_trainer_that_writes_no_adapter_is_a_failure_not_a_crash(self):
        self.put_data()
        s, a = self.load()
        s.mlx_lora_command = ["/bin/echo", "Test loss 1.0"]
        self.assertEqual(T.train_agent(s, a, do_extract=False), "failed")
        self.assertEqual(self.runs(), [])

    def test_leftover_staging_dir_is_removed(self):
        self.put_data()
        s, a = self.load()
        stale = s.adapters_dir / "scout_v1.new"
        stale.mkdir(parents=True)
        (stale / "old").write_text("x")
        with mock.patch.dict(os.environ, {"FAKE_LOSS": "1.0"}):
            self.assertEqual(T.train_agent(s, a, do_extract=False), "ok")
        self.assertFalse((s.adapters_dir / "scout_v1" / "old").exists())

    def test_extract_hook_gets_env_and_failure_stops_training(self):
        marker = self.d / "hook_env"
        self.write_cfg(extra_agent=f'''
            extract_command = ["bash", "-c", "echo $AGENT $DATA_DIR $E3D_QWEN_HOME $FROM_TOML > {marker}; exit 4"]
            [agent.env]
            FROM_TOML = "hello"
            ''')
        s, a = self.load()
        self.assertEqual(T.train_agent(s, a), "failed")
        agent, data_dir, _home, extra = marker.read_text().split()
        self.assertEqual((agent, data_dir, extra), ("scout", str(self.d / "data" / "scout"), "hello"))


class ExtractExampleTests(unittest.TestCase):
    def test_split_is_deterministic_and_complete(self):
        rows = [str(i) for i in range(100)]
        a = X.split(rows, 0.1, 0.1, 7)
        self.assertEqual([len(p) for p in a], [80, 10, 10])
        self.assertEqual(sorted(sum(a, [])), sorted(rows))
        self.assertEqual(a, X.split(rows, 0.1, 0.1, 7))

    def test_hook_writes_splits_and_label_dist(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "in.jsonl"
            src.write_text('{"text":"a"}\n' * 30)
            X.main(["--input", str(src), "--output-dir", str(Path(d) / "out")])
            out = Path(d) / "out"
            self.assertEqual(json.loads((out / "label_dist.json").read_text())["real_count"], 30)
            self.assertEqual(sum(T.count_lines(out / f"{n}.jsonl") for n in ("train", "valid", "test")), 30)

    def test_hook_rejects_non_json(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "in.jsonl"
            src.write_text("not json\n")
            with self.assertRaises(SystemExit):
                X.main(["--input", str(src), "--output-dir", d])


class OrchestratorTests(Base):
    def test_gate_trains_first_then_skips_without_new_data_then_force(self):
        self.put_data(real=100)
        s, a = self.load()
        now = datetime.now(timezone.utc)
        self.assertTrue(R.gate(s, a, now)[0])                     # no previous run
        with mock.patch.dict(os.environ, {"FAKE_LOSS": "1.0"}):
            T.train_agent(s, a, do_extract=False)
        ok, why = R.gate(s, a, now)
        self.assertFalse(ok, why)                                 # same data
        self.put_data(real=160)
        self.assertTrue(R.gate(s, a, now)[0])                     # +60 >= 50
        self.put_data(real=100)
        with mock.patch.dict(os.environ, {"FORCE_TRAIN": "1"}):
            self.assertTrue(R.gate(s, a, now)[0])

    def test_maintenance_flag_is_owned_and_removed_even_on_error(self):
        s, _ = self.load()
        with self.assertRaises(RuntimeError):
            with R.Maintenance(s):
                self.assertTrue(s.maintenance_flag.exists())
                raise RuntimeError("boom")
        self.assertFalse(s.maintenance_flag.exists())

    def test_maintenance_flag_set_by_a_human_is_left_alone(self):
        s, _ = self.load()
        s.state_dir.mkdir(parents=True)
        s.maintenance_flag.write_text("human")
        with R.Maintenance(s):
            pass
        self.assertEqual(s.maintenance_flag.read_text(), "human")

    def test_window_is_active_ignores_stale_pid_markers(self):
        m = self.d / "WINDOW_ACTIVE"
        m.write_text(f"{os.getpid()} job 2026-01-01T00:00:00\n")
        self.assertTrue(R.window_is_active(m))
        m.write_text("999999 job 2026-01-01T00:00:00\n")
        self.assertFalse(R.window_is_active(m))
        self.assertFalse(R.window_is_active(self.d / "missing"))

    def test_drain_times_out_while_a_window_is_active_and_succeeds_when_quiet(self):
        s, _ = self.load()
        s.state_dir.mkdir(parents=True)
        s.active_marker.write_text(f"{os.getpid()} job now\n")
        with mock.patch.object(R, "health", return_value={"queue_depth": 0}):
            s.drain_timeout_seconds = 1
            self.assertFalse(R.drain(s, poll=0.1))
            s.active_marker.unlink()
            s.drain_timeout_seconds = 5
            self.assertTrue(R.drain(s, poll=0.05))
        with mock.patch.object(R, "health", return_value={"queue_depth": 2}):
            s.drain_timeout_seconds = 1
            self.assertFalse(R.drain(s, poll=0.1))

    def test_full_run_pauses_trains_restarts_and_releases(self):
        self.write_cfg(extra_training='server_label = "x.test"')
        self.put_data(real=100)
        s, agents = T.load_config(self.cfg)
        events = []
        flag_during = []

        def fake_train(settings, a, do_extract):
            flag_during.append(settings.maintenance_flag.exists())
            events.append("train")
            return "ok"

        with mock.patch.object(R, "stop_server", side_effect=lambda _s: events.append("stop") or True), \
             mock.patch.object(R, "start_server", side_effect=lambda _s: events.append("start")), \
             mock.patch.object(R, "wait_for_health", side_effect=lambda *a, **k: events.append("health") or True), \
             mock.patch.object(R, "drain", return_value=True), \
             mock.patch.object(T, "train_agent", side_effect=fake_train):
            rc = R.run(s, agents)
        self.assertEqual(rc, 0)
        self.assertEqual(events, ["stop", "train", "start", "health"])
        self.assertEqual(flag_during, [True])
        self.assertFalse(s.maintenance_flag.exists())
        self.assertEqual(json.loads(s.status_file.read_text())["results"], {"scout": "ok"})

    def test_server_comes_back_and_flag_is_released_when_training_raises(self):
        self.put_data(real=100)
        s, agents = T.load_config(self.cfg)
        started = []
        with mock.patch.object(R, "stop_server", return_value=True), \
             mock.patch.object(R, "start_server", side_effect=lambda _s: started.append(1)), \
             mock.patch.object(R, "wait_for_health", return_value=True), \
             mock.patch.object(R, "drain", return_value=True), \
             mock.patch.object(T, "train_agent", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                R.run(s, agents)
        self.assertEqual(started, [1])
        self.assertFalse(s.maintenance_flag.exists())

    def test_nothing_to_train_touches_nothing_and_exits_zero(self):
        self.put_data(real=100)
        s, agents = T.load_config(self.cfg)
        with mock.patch.dict(os.environ, {"FAKE_LOSS": "1.0"}):
            T.train_agent(s, agents[0], do_extract=False)
        with mock.patch.object(R, "stop_server") as stop:
            self.assertEqual(R.run(s, agents), 0)
            stop.assert_not_called()
        self.assertFalse(s.maintenance_flag.exists())

    def test_dry_run_changes_nothing(self):
        self.put_data(real=100)
        s, agents = T.load_config(self.cfg)
        with mock.patch.object(R, "stop_server") as stop:
            self.assertEqual(R.run(s, agents, dry_run=True), 0)
            stop.assert_not_called()
        self.assertEqual(self.runs(), [])
        self.assertFalse(s.maintenance_flag.exists())

    def test_empty_server_label_never_calls_launchctl(self):
        s, _ = self.load()
        with mock.patch.object(R.subprocess, "run") as run:
            self.assertFalse(R.stop_server(s))
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
