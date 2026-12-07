# TARES: transition-aligned residual estimation and stabilization

TARES regularizes how the difference between a one-step actor and a flow reference changes near states in the training data. It uses symmetric probes along logged transitions and evaluates the actor and reference with the same latent input. Only the one-step actor is used at evaluation time.

## Setup

Run from the repository root on Linux with CUDA-enabled PyTorch 2.5 or newer and NumPy. Use OGBench 1.1.x for OGBench experiments. For D4RL, follow the [D4RL installation instructions](https://github.com/Farama-Foundation/D4RL#installation) and use a working legacy Gym and `mujoco-py` setup with NumPy 1.26 and Cython 0.29. You can install the benchmarks in separate environments and use the same absolute output directory for both. Planning and aggregation use only Python; training requires the benchmark environments and datasets.

## Experiment types

### Benchmark evaluation

[Benchmark notebook](TARES_Table1.ipynb) · CLI: `table1`

Train TARES on 50 state-based OGBench singletasks and 27 D4RL tasks (9 MuJoCo, 6 AntMaze and 12 Adroit). Each OGBench category equally weights its five tasks. The D4RL common aggregate uses 9 MuJoCo, 6 AntMaze and 8 Adroit human/cloned tasks. The four Adroit expert tasks belong to the separate full Adroit aggregate. The benchmark summary reports the standard deviation across per-seed group means. Published baselines are cited separately.

### Component ablations

[Ablation notebook](TARES_Focused_Ablations_3Task_3Seed_1M_DualCell.ipynb) · CLI: `table2`

Compare full TARES with four variants: no gradient projection, persistent auxiliary loss, Gaussian probe amplitudes, and uniform probe amplitudes. The runs use AntSoccer-Arena task 4, Scene task 2, and Pen-Cloned. Both amplitude variants keep the logged transition direction. The report pairs task and seed against full TARES. Final uses the 1M checkpoint; Late equally weights the 250K, 500K, 750K and 1M checkpoints.

### Auxiliary-off control

[Control notebook](TARES_Supported12_3Seed_1M_DualCell.ipynb) · CLI: `matched12`

Compare TARES with the auxiliary term disabled in the same code on the 12 tasks marked in the [task manifest](paper_tasks.csv), keeping the matching task and seed settings.

## How to run

Set `experiment` to `table1`, `table2`, or `matched12`:

```sh
experiment=table1
output="$PWD/runs"
python paper.py plan "$experiment" --output "$output"
python paper.py run "$experiment" --suite ogbench --gpu 0 --output "$output"
python paper.py run "$experiment" --suite d4rl --gpu 0 --output "$output"
python paper.py aggregate "$experiment" --output "$output"
```

For parallel workers, use one shard per process, for example `--shards 2 --shard 0 --gpu 0` and `--shards 2 --shard 1 --gpu 1`, with the same suite and output root. Use the same manifest and code revision for planning, running and aggregation. To try alternate task profiles, pass the complete CSV via `--profiles <csv>` to each command and use a separate output directory. Task membership, experiment grouping and reference-flow step counts stay fixed.

Each training configuration uses seeds 0, 1 and 2 and 1M updates. Evaluation uses 20 episodes at 250K, 500K and 750K, and 100 at 1M. OGBench reports success rates and D4RL reports normalized returns. Each run saves its configuration and checkpoints under the current source revision. To resume, use the same code, settings and output directory. Aggregation requires every planned run and evaluation checkpoint; look for the report or `incomplete_runs.csv` in the printed `reports/<experiment>/` directory.

## Implementation settings

The [task manifest](paper_tasks.csv) records environment IDs and actor/critic settings. The default profiles use [GFP settings](https://github.com/Simple-Robotics/guided-flow-policy/blob/1abbd5f0e287caf9bda70e7bc655d0a499ac8401/hyperparams/gfp_params.csv) for OGBench families and D4RL AntMaze/Adroit tasks. D4RL MuJoCo uses the corresponding GFP Minari-medium settings for each locomotor. Reference integration uses 10 Euler steps, or 30 for HumanoidMaze-Large.

The [training runner](tares_runner.py) calibrates an exponential moving average of the batch 75th percentile from 100K to 200K updates. It then applies the gated excess penalty and projects conflicting gradients, capping the auxiliary gradient at one quarter of the primary gradient norm. In full TARES the auxiliary weight follows a sine-squared window between 200,000 and 733,300 updates, with maximum 0.03 and zero weight at both endpoints. The persistent variant keeps the auxiliary term available after calibration.

Run the protocol checks with `python -m unittest -q`.
