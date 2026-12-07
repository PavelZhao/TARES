import collections
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout
import paper as p


class Protocol(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.manifest = p.HERE / "paper_tasks.csv"

    def make(self, mode):
        return p.make_plan(mode, self.root, self.manifest)

    def fake(self, j, omit=(), duplicate=None, wrong_episodes=False, changed_final=None, wrong_config=False):
        path = p.register_job(j).parent
        rows = [dict(step=s, dataset=j["dataset"], suite=j["suite"], method=j["method"], seed=j["seed"],
                     job_config="{}" if wrong_config else p.json_text(p.job_config(j)), score_kind=j["score_kind"],
                     eval_episodes=1 if wrong_episodes else j["final_eval_episodes"] if s==p.STEPS else j["eval_episodes"],
                     score=i+1) for i,s in enumerate(p.GRID) if s not in omit]
        if duplicate is not None:
            rows.append(dict(next(row for row in rows if row["step"] == duplicate)))
        p.write_csv(path/"metrics.csv",rows)
        result = {k: j[k] for k in ("dataset","suite","method","seed","steps","score_kind","profile")}
        result.update(job_config=p.job_config(j), eval_episodes=j["final_eval_episodes"], score=4 if changed_final is None else changed_final)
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
        self.assertEqual(p.checked_scores(jobs[0]),(4,2.5))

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
        with self.assertRaisesRegex(ValueError, "Runner or protocol version"):
            p.validate_job(job, runner_version="old")
        with self.assertRaisesRegex(ValueError, "Runner or protocol version"):
            p.validate_job(dict(job, protocol_version="old"))
        with self.assertRaisesRegex(ValueError, "Output directory"):
            p.validate_job(dict(job, output=str(self.root / "previous-run")))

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
