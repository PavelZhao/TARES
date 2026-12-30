import collections
import csv
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout
import paper as p
import run_identity
from evaluation_metrics import ogbench_success_flag


class Protocol(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.manifest = p.HERE / "paper_tasks.csv"

    def make(self, mode):
        return p.make_plan(mode, self.root, self.manifest)

    def fake(self, j, omit=(), duplicate=None, wrong_episodes=False, changed_final=None, wrong_config=False, overrides=None, rate_overrides=None, final_rate=None,
             raw_overrides=None, final_raw=None):
        path = p.register_job(j).parent
        rows = [dict(step=s, dataset=j["dataset"], suite=j["suite"], method=j["method"], seed=j["seed"],
                     job_config="{}" if wrong_config else p.json_text(p.job_config(j)), score_kind=j["score_kind"],
                     eval_episodes=1 if wrong_episodes else j["final_eval_episodes"] if s==p.STEPS else j["eval_episodes"],
                     score=5*(i+1) if j["suite"] == "ogbench" else i+1,
                     raw_return=(raw_overrides or {}).get(s, 42)) for i,s in enumerate(p.GRID) if s not in omit]
        for row in rows:
            row["score"] = (overrides or {}).get(row["step"], row["score"])
            row["success_rate"] = (rate_overrides or {}).get(row["step"], row["score"])
        if duplicate is not None:
            rows.append(dict(next(row for row in rows if row["step"] == duplicate)))
        p.write_csv(path/"metrics.csv",rows)
        result = {k: j[k] for k in ("dataset","suite","method","seed","steps","score_kind","profile")}
        result.update(job_config=p.job_config(j), eval_episodes=j["final_eval_episodes"],
                      score=(20 if j["suite"] == "ogbench" else 4) if changed_final is None else changed_final,
                      raw_return=42 if final_raw is None else final_raw)
        result["success_rate"] = result["score"] if final_rate is None else final_rate
        p.save_json(path/"final.json",result)

    def test_complete_matrices(self):
        for mode, n in [("table1",231),("table2",45),("matched12",72)]:
            with self.subTest(mode=mode):
                rows,jobs=self.make(mode)
                self.assertEqual(len(jobs),n)
                self.assertEqual(len({j["output"] for j in jobs}),n)
                self.assertTrue(all(j["steps"] == 1_000_000 for j in jobs))
                self.assertEqual({j["seed"] for j in jobs},{0,1,2})
        rows,_=self.make("table1")
        self.assertEqual(collections.Counter(r["cohort"] for r in rows),p.COHORT_COUNTS)
        self.assertEqual(collections.Counter(r["group"] for r in rows if r["suite"]=="d4rl"),p.GROUP_COUNTS)
        self.assertEqual(sorted(collections.Counter(r["group"] for r in rows if r["suite"]=="ogbench").values()),[5]*10)

    def test_protocol_schedule_and_euler_steps(self):
        for mode in p.MODES:
            with self.subTest(mode=mode):
                rows, jobs = self.make(mode)
                by_task = {r["dataset"]: r["group"] for r in rows}
                for job in jobs:
                    self.assertEqual(
                        (job["calibration_start"], job["calibration_end"], job["active_end"]),
                        (100_000, 200_000, 733_300),
                    )
                    group = by_task[job["dataset"]]
                    self.assertEqual(job["profile"]["flow_steps"], 30 if group == "humanoidmaze-large-navigate" else 10)

    def test_custom_profiles_keep_paper_euler_budget(self):
        with self.manifest.open(newline="", encoding="utf-8") as input_file:
            rows = list(csv.DictReader(input_file))
        custom = self.root / "custom.csv"
        for group, invalid_steps in (("humanoidmaze-large-navigate", "10"), ("scene-play", "30")):
            with self.subTest(group=group):
                altered = [dict(row) for row in rows]
                row = next(row for row in altered if row["group"] == group)
                row["flow_steps"] = invalid_steps
                p.write_csv(custom, altered)
                with self.assertRaisesRegex(ValueError, "paper requires .* Euler steps"):
                    p.make_plan("table1", self.root, custom)

    def test_control_only_changes_auxiliary(self):
        _, jobs = self.make("matched12")
        base, full = jobs[:2]
        self.assertEqual(base["lambda_max"],0)
        self.assertGreater(full["lambda_max"],0)
        ignore={"output","method","lambda_max"}
        self.assertEqual({k:v for k,v in base.items() if k not in ignore},
                         {k:v for k,v in full.items() if k not in ignore})

    def test_changed_configuration_has_new_path(self):
        _, a = self.make("table1")
        with self.manifest.open(newline="") as f:
            rows = list(csv.DictReader(f))
        rows[0]["alpha"] = "0.7"
        custom = self.root/"custom.csv"
        p.write_csv(custom,rows)
        _, b = p.make_plan("table1",self.root,custom)
        self.assertNotEqual(b[0]["output"],a[0]["output"])
        self.assertEqual(b[3]["output"],a[3]["output"])
        self.fake(a[0])
        self.assertFalse(Path(b[0]["output"]).exists())
        with self.assertRaises(ValueError):
            p.register_job(dict(b[0],output=a[0]["output"]))

    def test_unregistered_results_are_not_reused(self):
        _, jobs=self.make("table2")
        out=Path(jobs[0]["output"])
        out.mkdir(parents=True)
        (out/"final.json").write_text("{}")
        with self.assertRaisesRegex(ValueError,"unregistered"):
            p.register_job(jobs[0])

    def test_exact_checkpoint_and_final_score(self):
        _,jobs=self.make("table2")
        self.fake(jobs[0])
        self.assertEqual(p.checked_scores(jobs[0]),
                         (20, 12.5) if jobs[0]["suite"] == "ogbench" else (4, 2.5))

    def test_rejects_partial_duplicate_wrong_config_and_episodes(self):
        _,jobs=self.make("table2")
        for j,opts in zip(jobs,[
            {"omit":(500_000,)},{"duplicate":500_000},{"wrong_episodes":True},
            {"changed_final":123},{"wrong_config":True},
        ]):
            with self.subTest(opts=opts):
                self.fake(j,**opts)
                with self.assertRaises(ValueError):
                    p.checked_scores(j)

    def test_ogbench_requires_a_binary_environment_success_flag(self):
        for flag in (0, 1, 0.0, 1.0, False, True):
            self.assertEqual(ogbench_success_flag({"success": flag}), float(flag))
        for info in ({}, None, {"success": -1}, {"success": 2}, {"success": 0.5},
                     {"success": float("nan")}, {"success": "1"}, {"success": 1+0j}):
            with self.subTest(info=info), self.assertRaisesRegex(ValueError, "OGBench"):
                ogbench_success_flag(info)

    def test_evaluation_rejects_partial_and_nonfinite_episodes(self):
        import ast
        from contextlib import nullcontext
        from math import isfinite
        from types import SimpleNamespace
        from unittest.mock import Mock

        # Exercise the production loop with deterministic test doubles; no GPU,
        # Gym, benchmark dataset, Torch or optional Python dependency required.
        source = ast.parse(p.RUNNER.read_text())
        fn = next(node for node in source.body if isinstance(node, ast.FunctionDef)
                  and node.name == "evaluate_policy")
        value = Mock()
        value.unsqueeze.return_value = value
        value.clamp.return_value = [value]
        value.cpu.return_value = value
        value.numpy.return_value = [0.0]
        actor = Mock(training=True, action_dim=1, return_value=value)
        avg = lambda x: sum(x) / len(x)
        np = SimpleNamespace(
            float32=float, generic=(), asarray=lambda x, _: x, mean=avg,
            random=SimpleNamespace(default_rng=lambda _: Mock()),
        )
        call = Mock()
        scope = dict(np=np, math=SimpleNamespace(isfinite=isfinite), env_reset=lambda *_: ([0.0], {}),
                     env_step=call, denormalize_action=lambda a, *_: a,
                     ogbench_success_flag=ogbench_success_flag,
                     DatasetArrays=object, OneStepActor=object,
                     torch=SimpleNamespace(device=object, no_grad=nullcontext,
                                           as_tensor=lambda *a, **k: value, float32=float))
        exec(compile(ast.Module(body=[fn], type_ignores=[]), str(p.RUNNER), "exec"), scope)
        evaluate = scope["evaluate_policy"]
        env = SimpleNamespace(spec=SimpleNamespace(max_episode_steps=1))
        dataset = SimpleNamespace(suite="ogbench", action_low=[-1.0], action_high=[1.0])
        call.return_value = ([0.0], 1.0, True, False, {"success": 1})
        self.assertEqual(evaluate(env, dataset, actor, episodes=1, seed=0, device="cpu"),
                         {"score": 100.0, "raw_return": 1.0, "success_rate": 100.0})
        for reward, done, reason in ((0.0, False, "horizon"), (float("nan"), True, "nonfinite")):
            call.return_value = ([0.0], reward, done, False, {"success": 1})
            actor.train.reset_mock()
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                evaluate(env, dataset, actor, episodes=1, seed=0, device="cpu")
            actor.train.assert_called_once_with(True)

    def test_ogbench_bounds_and_metric_agreement(self):
        _, jobs = self.make("table2")
        job = next(j for j in jobs if j["suite"] == "ogbench")
        self.fake(job, overrides={p.GRID[0]: 0, p.STEPS: 100}, changed_final=100)
        self.assertEqual(p.checked_scores(job), (100, 31.25))
        for kwargs in ({"overrides": {p.GRID[0]: -0.1}},
                       {"overrides": {p.STEPS: 120}, "changed_final": 120},
                       {"overrides": {p.GRID[0]: "nan"}},
                       {"rate_overrides": {p.GRID[0]: 2}},
                       {"overrides": {p.GRID[0]: 1}},
                       {"overrides": {p.STEPS: 99.5}, "changed_final": 99.5},
                       {"final_rate": 120}, {"final_rate": 3}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.fake(job, **kwargs)
                p.checked_scores(job)

    def test_d4rl_normalized_returns_are_not_percentages(self):
        _, jobs = self.make("table2")
        job = next(j for j in jobs if j["suite"] == "d4rl")
        self.fake(job, overrides={p.GRID[0]: -20, p.STEPS: 120},
                  rate_overrides={p.GRID[0]: 0, p.STEPS: 0}, changed_final=120, final_rate=0)
        self.assertEqual(p.checked_scores(job), (120, 26.25))

    def test_raw_return_is_finite_and_final_rows_match(self):
        _, jobs = self.make("table2")
        for suite in ("ogbench", "d4rl"):
            job = next(j for j in jobs if j["suite"] == suite)
            for kwargs in ({"raw_overrides": {p.GRID[0]: "nan"}},
                           {"raw_overrides": {p.STEPS: 41}}, {"final_raw": 41}):
                with self.subTest(suite=suite, kwargs=kwargs):
                    self.fake(job, **kwargs)
                    with self.assertRaisesRegex(ValueError, "nonfinite score|final raw return"):
                        p.checked_scores(job)

    def test_impossible_ogbench_metric_prevents_public_summary(self):
        rows, jobs = self.make("table2")
        for job in jobs:
            self.fake(job)
        with redirect_stdout(io.StringIO()):
            report = p.aggregate("table2", self.root, rows, jobs)
        bad = next(j for j in jobs if j["suite"] == "ogbench")
        self.fake(bad, overrides={p.STEPS: 99.5}, changed_final=99.5)
        with self.assertRaises(SystemExit):
            p.aggregate("table2", self.root, rows, jobs)
        self.assertFalse(report.exists())
        with (report.parent / "incomplete_runs.csv").open() as stream:
            bad_rows = list(csv.DictReader(stream))
        self.assertEqual(len(bad_rows), 1)
        self.assertIn("impossible for 100 episodes", bad_rows[0]["issue"])

    def test_table2_requires_all_45_runs_and_all_pairs(self):
        rows,jobs=self.make("table2")
        for j in jobs[:-1]:self.fake(j)
        with self.assertRaises(SystemExit):
            p.aggregate("table2",self.root,rows,jobs)
        self.assertEqual(list(self.root.rglob("table2.csv")),[])
        self.fake(jobs[-1])
        with redirect_stdout(io.StringIO()):
            f=p.aggregate("table2",self.root,rows,jobs)
        with f.open() as stream:
            summary=list(csv.DictReader(stream))
        self.assertEqual(len(summary),5)
        self.assertTrue(all(int(r["pairs"])==9 for r in summary))
        self.fake(jobs[-1],omit=(500_000,))
        with self.assertRaises(SystemExit):
            p.aggregate("table2",self.root,rows,jobs)
        self.assertFalse(f.exists())

    def test_version_and_checkpoint_checks(self):
        _, jobs = self.make("table2")
        job = jobs[0]
        config = p.validate_job(job)
        ckpt = dict(job_config=config, device_type="cuda")
        p.validate_checkpoint(ckpt, config, "cuda")
        for altered in ({}, dict(ckpt, device_type="cpu"),
                        dict(ckpt, job_config=dict(config, active_end=999_999)),
                        dict(ckpt, job_config=dict(config, seed=False))):
            with self.assertRaisesRegex(ValueError, "Checkpoint does not match"):
                p.validate_checkpoint(altered, config, "cuda")
        with self.assertRaisesRegex(ValueError, "Runner source or protocol version"):
            p.validate_job(dict(job, runner_version="old"))
        with self.assertRaisesRegex(ValueError, "Runner source or protocol version"):
            p.validate_job(dict(job, protocol_version="old"))
        with self.assertRaisesRegex(ValueError, "Output directory"):
            p.validate_job(dict(job, output=str(self.root / "previous-run")))

    def test_runner_source_edit_changes_actual_cli_plan_without_version_bump(self):
        checkout = self.root / "checkout"
        checkout.mkdir()
        for name in (*run_identity._SOURCES, "paper_tasks.csv"):
            shutil.copyfile(p.HERE / name, checkout / name)
        command = [sys.executable, "-B", str(checkout / "paper.py"), "plan", "table2",
                   "--output", str(self.root / "runs")]
        original = json.loads(subprocess.check_output(command, text=True))["plan"]
        runner = checkout / "tares_runner.py"
        before = runner.read_bytes().replace(b"\r\n", b"\n")
        runner.write_bytes(before.replace(b"\n", b"\r\n"))
        self.assertEqual(json.loads(subprocess.check_output(command, text=True))["plan"], original)
        old = b"maximum * math.sin(math.pi * u) ** 2"
        self.assertEqual(before.count(old), 1)
        runner.write_bytes(before.replace(old, old[:-1] + b"4"))
        updated = json.loads(subprocess.check_output(command, text=True))["plan"]
        self.assertEqual(len(original), 45)
        self.assertEqual(len(updated), len(original))
        for old_job, new_job in zip(original, updated):
            ignore = {"source_revision", "output"}
            self.assertEqual({k: v for k, v in old_job.items() if k not in ignore},
                             {k: v for k, v in new_job.items() if k not in ignore})
            self.assertNotEqual(old_job["source_revision"], new_job["source_revision"])
            self.assertNotEqual(old_job["output"], new_job["output"])

    def test_source_mismatch_blocks_start_resume_skip_and_aggregation(self):
        rows, jobs = self.make("table2")
        example = next(j for j in jobs if j["suite"] == "d4rl")
        for job in jobs:
            self.fake(job)
        with redirect_stdout(io.StringIO()):
            old_report = p.aggregate("table2", self.root, rows, jobs)
        old_report_bytes = old_report.read_bytes()
        old_job = Path(example["output"]) / "job.json"
        old_job_bytes = old_job.read_bytes()
        ckpt = dict(job_config=p.job_config(example), device_type="cuda")

        with patch.object(p.subprocess, "run") as runner:
            p.run_worker([example], gpu=None)
            runner.assert_not_called()

        new_identity = dict(run_identity.current_identity(), source_revision="updated-source")
        with patch.object(p, "current_identity", return_value=new_identity):
            for action in (lambda: p.validate_job(example), lambda: p.register_job(example),
                           lambda: p.run_worker([example], gpu=None),
                           lambda: p.aggregate("table2", self.root, rows, jobs)):
                with self.assertRaisesRegex(ValueError, "Runner source or protocol version"):
                    action()
            _, new_jobs = self.make("table2")
            updated = next(j for j in new_jobs if j["suite"] == "d4rl")
            with self.assertRaisesRegex(ValueError, "Checkpoint does not match"):
                p.validate_checkpoint(ckpt, p.validate_job(updated), "cuda")
            new_job = p.register_job(updated)
            for name in ("metrics.csv", "final.json"):
                shutil.copyfile(old_job.parent / name, new_job.parent / name)
            with patch.object(p.subprocess, "run") as runner:
                with self.assertRaisesRegex(ValueError, "final record differs"):
                    p.run_worker([updated], gpu=None)
                runner.assert_not_called()
            with self.assertRaises(SystemExit):
                p.aggregate("table2", self.root, rows, new_jobs)
            final = new_job.parent / "final.json"
            final.unlink()
            (new_job.parent / "metrics.csv").unlink()
            with patch.object(p.subprocess, "run") as runner, redirect_stdout(io.StringIO()):
                p.run_worker([updated], gpu=None)
                runner.assert_called_once()
        self.assertEqual(old_report.read_bytes(), old_report_bytes)
        self.assertEqual(old_job.read_bytes(), old_job_bytes)
        self.assertEqual(list(self.root.rglob("table2.csv")), [old_report])

    def test_rejects_changed_plan_without_removing_earlier_report(self):
        rows, jobs = self.make("table2")
        for job in jobs:
            self.fake(job)
        previous = self.root / "reports" / "table2" / "archived" / "table2.csv"
        previous.parent.mkdir(parents=True)
        previous.write_text("archive")
        with redirect_stdout(io.StringIO()):
            report = p.aggregate("table2", self.root, rows, jobs)
        with self.assertRaisesRegex(ValueError, "exactly one planned run"):
            p.aggregate("table2", self.root, rows, [*jobs[:-1], jobs[0]])
        changed = [dict(jobs[0], log_every=1), *jobs[1:]]
        with self.assertRaisesRegex(ValueError, "Report plan changed"):
            p.aggregate("table2", self.root, rows, changed)
        self.assertTrue(report.exists())
        self.assertEqual(previous.read_text(), "archive")

    def test_final_config_checks_all_settings(self):
        _, jobs = self.make("table2")
        job = jobs[0]
        self.fake(job)
        path = Path(job["output"]) / "final.json"
        final = json.loads(path.read_text())
        final["job_config"]["eval_seed"] += 1
        p.save_json(path, final)
        with self.assertRaisesRegex(ValueError, "final record differs"):
            p.checked_scores(job)

    def test_table1_expert_excluded_from_common_average(self):
        rows,_=self.make("table1")
        data={(r["dataset"],p.FULL,s): (100 if r["cohort"]=="adroit_expert_extra" else 0,0)
              for r in rows for s in p.SEEDS}
        values={r["group"]:r for r in p.table1_rows(rows,data)}
        self.assertEqual(values["D4RL common (23)"]["mean"],0)
        self.assertEqual(values["D4RL common (23)"]["tasks"],23)
        self.assertAlmostEqual(values["Adroit all (12)"]["mean"],400/12)
        self.assertEqual(values["OGBench (50)"]["tasks"],50)

    def test_notebook_entrypoints_execute_plan_only(self):
        for path in sorted(p.HERE.glob("*.ipynb")):
            with self.subTest(notebook=path.name):
                nb=json.loads(path.read_text())
                ns={}
                with redirect_stdout(io.StringIO()) as out:
                    for cell in nb["cells"]:
                        if cell["cell_type"]=="code":
                            exec(compile("".join(cell["source"]),str(path),"exec"),ns)
                self.assertIn("Plan only:",out.getvalue())


if __name__ == "__main__":
    unittest.main()
