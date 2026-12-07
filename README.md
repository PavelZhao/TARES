# TARES: transition-aligned residual estimation and stabilization

TARES controls the local state sensitivity of the residual between a one-step value actor and a flow reference. The regularizer is used during training. Evaluation uses the one-step actor.

## Experiments

| Entry | Scope | Runs |
| --- | --- | ---: |
| [Table 1 notebook](TARES_Table1.ipynb) | 50 state-based OGBench singletasks; 9 D4RL MuJoCo, 6 AntMaze and 12 Adroit tasks | 231 |
| [Table 2 notebook](TARES_Focused_Ablations_3Task_3Seed_1M_DualCell.ipynb) | Full TARES, no projection, persistent auxiliary loss, Gaussian amplitude and uniform amplitude on AntSoccer-Arena task 4, Scene task 2 and Pen-Cloned | 45 |
| [Auxiliary-off control notebook](TARES_Supported12_3Seed_1M_DualCell.ipynb) | Same-code TARES and auxiliary-off control on a 12-task subset | 72 |

Each configuration uses three training seeds (0, 1, 2) and 1M updates. The D4RL common average covers 23 non-overlapping tasks: 9 MuJoCo, 6 AntMaze and 8 Adroit human/cloned. The 4 Adroit expert tasks enter Adroit (12) only. Table 1 commands generate the TARES column; published comparison scores follow their cited sources.

[The task manifest](paper_tasks.csv) lists every environment ID, group, and actor/critic setting. OGBench uses the corresponding GFP family profiles and D4RL AntMaze/Adroit use the task profiles from the [GFP parameter table](https://github.com/Simple-Robotics/guided-flow-policy/blob/1abbd5f0e287caf9bda70e7bc655d0a499ac8401/hyperparams/gfp_params.csv). D4RL MuJoCo presets transfer the corresponding GFP Minari-medium profile for each locomotor. If using a different task profile, pass a complete manifest with `--profiles <csv>`; task membership, table grouping, and the reference-flow integration budget stay fixed (10 Euler steps, or 30 for HumanoidMaze-Large).

## Setup and commands

Run from the repository root on Linux with a CUDA-enabled PyTorch installation (2.5 or newer), NumPy and the benchmark packages. Use OGBench 1.1.x for the OGBench runs. For legacy D4RL use a working Gym/D4RL and `mujoco-py` setup, NumPy 1.26 and Cython 0.29; see the [D4RL installation instructions](https://github.com/Farama-Foundation/D4RL#installation). The two benchmark runtimes can be installed in separate environments and run with `--suite ogbench` and `--suite d4rl` against the same absolute output directory. Dataset download and simulator setup are needed only for execution.

```sh
python paper.py plan table1
python paper.py run table1 --suite ogbench --gpu 0 --output ./runs
python paper.py run table1 --suite d4rl --gpu 0 --output ./runs
python paper.py aggregate table1 --output ./runs

python paper.py plan table2
python paper.py run table2 --suite ogbench --gpu 0 --output ./runs
python paper.py run table2 --suite d4rl --gpu 0 --output ./runs
python paper.py aggregate table2 --output ./runs
```

Replace the experiment name with `matched12` for the auxiliary-off subset. For independent workers use one shard per process, for example `--shards 2 --shard 0 --gpu 0` and `--shards 2 --shard 1 --gpu 1`, with the same suite and output root. Use the same manifest for planning, training, and aggregation. `plan` prints resolved settings without importing either simulator or starting training.

The progress evaluations at 250K, 500K and 750K use 20 episodes each; the 1M evaluation uses 100. OGBench scores are success rates and D4RL scores are normalized returns, both on the 0–100 convention (D4RL scores can extend beyond it). For Table 2, Final uses the 1M score and Late weights the four evaluation checkpoints equally. The summary averages matched task–seed differences relative to full TARES. Table 1 groups equally weight tasks and reports the standard deviation across per-seed group means. The report scripts require the complete task, method, seed and checkpoint sets. If anything is missing, see `incomplete_runs.csv` instead of a partial paper table.

Each job saves its full configuration and checkpoints under a run directory named for the current protocol and training source. Launching, resuming, skipping completed jobs, and reporting all check that the saved settings and training source match the current plan. Source edits automatically use a new directory. Earlier outputs are left in place; to resume an earlier run, use the same code revision and settings that started it. Reports are written under that run directory in `reports/<experiment>/`. Use a separate `--output` directory for a different manifest.

## Implementation

[The training runner](tares_runner.py) constructs the transition-aligned symmetric probes and evaluates the actor–flow residual using a shared latent. It calibrates an exponential moving average of the batch 75th percentile from 100K to 200K, then applies the gated excess penalty, conflict projection and 0.25 gradient norm cap. The auxiliary weight follows a sine-squared window at normalized training progress `0.20 < step / total_updates < 0.7333`, with maximum 0.03. At 1M updates, the endpoints are 200,000 and 733,300; the weight is zero at both endpoints. The persistent variant keeps the auxiliary term available after calibration. The amplitude variants change the amplitude source while keeping the logged transition direction.

Run the local protocol checks with `python -m unittest -q`.
