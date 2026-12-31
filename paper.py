"""Plan, run and aggregate TARES experiments. Planning/aggregation need only Python."""
import argparse
import csv
import itertools
import json
import math
import os
from pathlib import Path
import statistics as stats
import subprocess
import sys
from urllib.parse import quote

from evaluation_metrics import checked_aggregate_score, checked_score
from run_identity import current_identity, output_namespace

HERE = Path(__file__).resolve().parent
RUNNER = HERE / "tares_runner.py"
STEPS = 1_000_000
SEEDS = (0, 1, 2)
GRID = (250_000, 500_000, 750_000, STEPS)
# The paper defines the intervention window in normalized progress.
# The endpoint is 0.7333 (not the repeating decimal 0.73333...).
CALIBRATION_START = 10 * STEPS // 100
CALIBRATION_END = 20 * STEPS // 100
ACTIVE_END = 7333 * STEPS // 10_000
FULL = "tares"
OFF = "auxiliary_off"
ABLATIONS = (FULL, "no_projection", "persistent_auxiliary", "gaussian_amplitude", "uniform_amplitude")
MODES = ("table1", "table2", "matched12")
PROFILE_TYPES = {
    "batch_size": int, "discount": float, "flow_steps": int, "q_agg": str,
    "target_agg": str, "guidance_agg": str, "alpha": float, "eta_temperature": float,
}
DEFAULTS = dict(
    steps=STEPS, eval_every=GRID[0], eval_episodes=20, final_eval_episodes=100,
    log_every=10_000, save_every=50_000, require_gpu=True, hidden=512, depth=4,
    time_dim=64, lr=3e-4, tau=0.005, probe_radius=0.08, probe_steps=100_000,
    probe_burn_in=2_000, calibration_start=CALIBRATION_START, calibration_end=CALIBRATION_END,
    active_end=ACTIVE_END, budget_multiplier=1.25, budget_ema_beta=0.99,
    min_tangent_budget=1e-4, lambda_max=0.03, auxiliary_grad_ratio=0.25,
    safety_margin=0.0, safety_temperature=0.05, max_residual=1.5,
    min_probe_rms=1e-4, min_gate_mass=0.05, probe_denominator_floor=1e-6,
)
COHORT_COUNTS = {"ogbench50": 50, "d4rl_common23": 23, "adroit_expert_extra": 4}
GROUP_COUNTS = {"mujoco": 9, "antmaze": 6, "adroit": 12}


def read_manifest(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    published = HERE / "paper_tasks.csv"
    with published.open(newline="", encoding="utf-8") as f:
        ref = {r["dataset"]: r for r in csv.DictReader(f)}
    if {r["dataset"] for r in rows} != ref.keys() or len(rows) != len(ref):
        raise ValueError("The manifest must contain exactly the 77 listed dataset IDs, each once.")
    for row in rows:
        for key in ("suite", "group", "cohort", "matched12", "ablation"):
            if row[key] != ref[row["dataset"]][key]:
                raise ValueError(f"{row['dataset']}: cannot change paper grouping or experiment membership")
        row["profile"] = {k: typ(row[k]) for k, typ in PROFILE_TYPES.items()}
        p = row["profile"]
        expected_flow_steps = 30 if row["group"] == "humanoidmaze-large-navigate" else 10
        if p["flow_steps"] != expected_flow_steps:
            raise ValueError(f"{row['dataset']}: the paper requires {expected_flow_steps} Euler steps")
        if not (p["batch_size"] > 0 and p["flow_steps"] > 0 and
                0 < p["discount"] <= 1 and p["alpha"] > 0 and p["eta_temperature"] >= 0 and
                math.isfinite(p["alpha"]) and math.isfinite(p["eta_temperature"])):
            raise ValueError(f"{row['dataset']}: invalid numerical profile")
        if p["q_agg"] not in ("min", "mean", "max") or any(
            p[k] not in ("actor", "flow", "vabc", "min", "mean", "max")
            for k in ("target_agg", "guidance_agg")
        ):
            raise ValueError(f"{row['dataset']}: invalid critic aggregation")
        if not row["profile_source"] or not row["profile_key"]:
            raise ValueError(f"{row['dataset']}: profile source and key are required")
    return rows


def json_text(x):
    return json.dumps(x, sort_keys=True, allow_nan=False)


def job_config(job):
    return {key: value for key, value in job.items() if key != "output"}


def same_config(actual, expected):
    return json_text(actual) == json_text(expected)


def output_suffix(config):
    """Readable job path; the complete saved configuration is the authority."""
    profile = config["profile"]
    profile_dir = ",".join(quote(str(profile[k]), safe="") for k in PROFILE_TYPES)
    parts = (output_namespace(config), config["mode"], config["suite"], config["dataset"],
             config["method"], f"seed_{config['seed']}", profile_dir)
    if any(part in ("", ".", "..") or "/" in part or "\\" in part for part in parts):
        raise ValueError("Invalid job path component")
    return Path(*parts)


def validate_job(job):
    config = job_config(job)
    if any(config.get(key) != value for key, value in current_identity().items()):
        raise ValueError("Runner source or protocol version differs from the planned job")
    path = Path(job["output"])
    suffix = output_suffix(config)
    if not path.is_absolute() or path.parts[-len(suffix.parts):] != suffix.parts:
        raise ValueError("Output directory does not match the planned job")
    return config


def validate_checkpoint(checkpoint, config, device_type):
    if not same_config(checkpoint.get("job_config"), config) or checkpoint.get("device_type") != device_type:
        raise ValueError("Checkpoint does not match this run or device type")


def make_plan(mode, root, profiles):
    rows = read_manifest(profiles)
    methods = (FULL,)
    if mode == "table2":
        rows = [r for r in rows if r["ablation"] == "1"]
        methods = ABLATIONS
    elif mode == "matched12":
        rows = [r for r in rows if r["matched12"] == "1"]
        methods = (OFF, FULL)
    elif mode != "table1":
        raise ValueError(mode)
    jobs = []
    source_identity = current_identity()
    for row, seed, method in itertools.product(rows, SEEDS, methods):
        identity = dict(DEFAULTS, **source_identity,
                        mode=mode, dataset=row["dataset"],
                        suite=row["suite"], method=method, seed=seed, eval_seed=1024+1000*seed,
                        score_kind="normalized_return" if row["suite"] == "d4rl" else "success_rate",
                        profile=dict(row["profile"]), profile_source=row["profile_source"],
                        profile_key=row["profile_key"])
        if method == OFF:
            identity["lambda_max"] = 0.0
        path = Path(root).resolve() / output_suffix(identity)
        jobs.append(dict(identity, output=str(path)))
    return rows, jobs


def save_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json_text(value) + "\n", encoding="utf-8")
    temp.replace(path)


def register_job(job):
    validate_job(job)
    out = Path(job["output"])
    out.mkdir(parents=True, exist_ok=True)
    path = out / "job.json"
    if path.exists():
        if not same_config(json.loads(path.read_text()), job):
            raise ValueError(f"Configuration differs from existing job: {out}")
    else:
        if any(out.iterdir()):
            raise ValueError(f"Refusing unregistered existing artifacts: {out}")
        save_json(path, job)
    return path


def checked_scores(job):
    config = validate_job(job)
    out = Path(job["output"])
    if not same_config(json.loads((out / "job.json").read_text()), job):
        raise ValueError("job configuration mismatch")
    final = json.loads((out / "final.json").read_text())
    keys = ("dataset", "suite", "method", "seed", "steps", "score_kind", "profile")
    if (not same_config(final.get("job_config"), config)
            or any(not same_config(final.get(k), job[k]) for k in keys)):
        raise ValueError("final record differs from the planned job")
    scores = {}
    final_raw = None
    with (out / "metrics.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            step = int(row["step"])
            if step not in GRID or step in scores:
                raise ValueError(f"unexpected or duplicate evaluation step: {step}")
            expected = job["final_eval_episodes"] if step == STEPS else job["eval_episodes"]
            if (row.get("job_config") != json_text(config) or row.get("score_kind") != job["score_kind"]
                or any(row.get(k) != str(job[k]) for k in ("dataset", "suite", "method", "seed"))
                or int(row["eval_episodes"]) != expected):
                raise ValueError("wrong evaluation configuration")
            scores[step] = checked_aggregate_score(row, job["score_kind"], expected)
            if step == STEPS:
                final_raw = checked_score(row["raw_return"], "raw_return")
    if set(scores) != set(GRID):
        raise ValueError(f"expected evaluation steps {GRID}, found {sorted(scores)}")
    final_score = checked_aggregate_score(final, job["score_kind"], job["final_eval_episodes"])
    if final["eval_episodes"] != job["final_eval_episodes"] or final_score != scores[STEPS]:
        raise ValueError("final score does not match the 1M evaluation")
    if checked_score(final["raw_return"], "raw_return") != final_raw:
        raise ValueError("final raw return does not match the 1M evaluation")
    return scores[STEPS], stats.mean(scores[s] for s in GRID)


def write_csv(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as f:
        if rows:
            writer = csv.DictWriter(f, rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    temp.replace(path)


def table1_rows(rows, data):
    def subset(label, flag):
        tasks = [r["dataset"] for r in rows if flag(r)]
        n = len(tasks)
        values = [stats.mean(data[t, FULL, s][0] for t in tasks) for s in SEEDS]
        # Compute across per-seed group means, without mixing seed and task variation.
        return dict(group=label, tasks=n, seeds=len(SEEDS), mean=stats.mean(values), std=stats.stdev(values))
    groups = list(dict.fromkeys(r["group"] for r in rows if r["suite"] == "ogbench"))
    out = [subset(g, lambda r: r["group"] == g) for g in groups]
    out.append(subset("OGBench (50)", lambda r: r["cohort"] == "ogbench50"))
    for g in ("mujoco", "antmaze"):
        out.append(subset(g, lambda r: r["group"] == g))
    out.extend([
        subset("Adroit human/cloned (8)", lambda r: r["group"] == "adroit" and r["cohort"] == "d4rl_common23"),
        subset("Adroit all (12)", lambda r: r["group"] == "adroit"),
        subset("D4RL common (23)", lambda r: r["cohort"] == "d4rl_common23"),
    ])
    return out


def paired_rows(rows, data, mode):
    methods = ABLATIONS if mode == "table2" else (OFF, FULL)
    base = FULL if mode == "table2" else OFF
    pairs = []
    for r, seed, method in itertools.product(rows, SEEDS, methods):
        task = r["dataset"]
        score, late = data[task, method, seed]
        bscore, blate = data[task, base, seed]
        pairs.append(dict(dataset=task, seed=seed, method=method, baseline=base,
                          final=score, late=late, final_delta=score-bscore, late_delta=late-blate))
    summary = []
    for method in methods:
        block = [p for p in pairs if p["method"] == method]
        summary.append(dict(method=method, tasks=len(rows), seeds=len(SEEDS), pairs=len(block),
                            final_delta=stats.mean(p["final_delta"] for p in block),
                            late_delta=stats.mean(p["late_delta"] for p in block)))
    return pairs, summary


def aggregate(mode, root, rows, jobs):
    if not jobs:
        raise ValueError("Empty experiment plan")
    methods = { "table1": (FULL,), "table2": ABLATIONS, "matched12": (OFF, FULL) }[mode]
    expected = {(r["dataset"], method, seed) for r, method, seed in itertools.product(rows, methods, SEEDS)}
    actual = [(j["dataset"], j["method"], j["seed"]) for j in jobs]
    if set(actual) != expected or len(actual) != len(expected) or any(j["mode"] != mode for j in jobs):
        raise ValueError("Report requires exactly one planned run per task, method and seed")
    config = sorted((validate_job(j) for j in jobs), key=json_text)
    out = Path(root).resolve() / output_namespace(config[0]) / "reports" / mode
    out.mkdir(parents=True, exist_ok=True)
    receipt = out / "plan.json"
    if receipt.exists():
        if not same_config(json.loads(receipt.read_text()), config):
            raise ValueError("Report plan changed; use a separate --output directory")
    else:
        if any(out.iterdir()):
            raise ValueError("Refusing unregistered existing report artifacts")
        save_json(receipt, config)
    data, failures = {}, []
    for job in jobs:
        try:
            data[job["dataset"], job["method"], job["seed"]] = checked_scores(job)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            failures.append(dict(dataset=job["dataset"], method=job["method"], seed=job["seed"], issue=str(exc)))
    write_csv(out / "incomplete_runs.csv", failures)
    file = out / f"{mode}.csv"
    if failures:
        file.unlink(missing_ok=True)
        (out / "paired_runs.csv").unlink(missing_ok=True)
        (out / "task_scores.csv").unlink(missing_ok=True)
        raise SystemExit(f"{len(failures)}/{len(jobs)} incomplete or incompatible runs. See {out/'incomplete_runs.csv'}")
    if mode == "table1":
        write_csv(file, table1_rows(rows, data))
        write_csv(out / "task_scores.csv", [dict(dataset=r["dataset"], seed=seed,
                  final=data[r["dataset"], FULL, seed][0]) for r in rows for seed in SEEDS])
    else:
        pairs, summary = paired_rows(rows, data, mode)
        write_csv(out / "paired_runs.csv", pairs)
        write_csv(file, summary)
    print(file)
    return file


def run_worker(jobs, gpu):
    import fcntl  # legacy D4RL environment follows the Linux experiment setup
    env = dict(os.environ, MUJOCO_GL=os.environ.get("MUJOCO_GL", "egl"))
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import importlib.metadata as metadata
    for job in jobs:
        validate_job(job)
    if any(j["suite"] == "ogbench" for j in jobs):
        version = metadata.version("ogbench")
        if not version.startswith("1.1."):
            raise SystemExit(f"Install OGBench 1.1.x for this protocol (found {version}).")
    for job in jobs:
        out = Path(job["output"])
        out.parent.mkdir(parents=True, exist_ok=True)
        with (out.parent / (out.name + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            path = register_job(job)
            if (out / "final.json").exists():
                checked_scores(job)
                continue
            print(f"{job['dataset']} · {job['method']} · seed {job['seed']}", flush=True)
            subprocess.run([sys.executable, "-u", str(RUNNER), "--job", str(path)], env=env, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", "run", "aggregate"))
    p.add_argument("experiment", choices=MODES)
    p.add_argument("--output", type=Path, default=Path("runs"))
    p.add_argument("--profiles", type=Path, default=HERE / "paper_tasks.csv")
    p.add_argument("--suite", choices=("ogbench", "d4rl"))
    p.add_argument("--gpu", type=int)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    args = p.parse_args()
    if not 0 <= args.shard < args.shards:
        p.error("require 0 <= shard < shards")
    if args.action == "aggregate" and (args.suite or args.shards != 1):
        p.error("paper summaries require all tasks/seeds (no suite/shard filters)")
    rows, jobs = make_plan(args.experiment, args.output, args.profiles)
    work = [j for j in jobs if not args.suite or j["suite"] == args.suite][args.shard::args.shards]
    if args.action == "plan":
        print(json_text(dict(experiment=args.experiment, jobs=len(work), full_jobs=len(jobs), plan=work)))
    elif args.action == "run":
        run_worker(work, args.gpu)
    else:
        aggregate(args.experiment, args.output, rows, jobs)


if __name__ == "__main__":
    main()
