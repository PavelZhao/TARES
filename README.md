# TARES: transition-aligned residual estimation and stabilization

TARES regularizes how the difference between a one-step actor and a flow reference changes near states in the training data. It uses symmetric probes along logged transitions and evaluates the actor and reference with the same latent input. Only the one-step actor is used at evaluation time.

This repository ships code, experiment settings, and instructions, not datasets, model weights, logs, or experimental results.

## Setup

Run from the repository root on Linux with CUDA-enabled PyTorch 2.5 or newer and NumPy. Use OGBench 1.1.x for OGBench experiments. For D4RL, follow the [D4RL installation instructions](https://github.com/Farama-Foundation/D4RL#installation) and use a working legacy Gym and `mujoco-py` setup with NumPy 1.26 and Cython 0.29. You can install the benchmarks in separate environments and use the same absolute output directory for both. Planning and aggregation use only Python; training requires the benchmark environments and datasets.

## Run experiments

Open a notebook from the repository root, check its benchmark environment and output path, and run the cells in order. Select `run` to train and evaluate:

- **Benchmark evaluation:** [Benchmark notebook](TARES_Table1.ipynb). Train and evaluate on the state-based OGBench and D4RL tasks. OGBench reports success rates; D4RL reports normalized returns.
- **Component ablations:** [Ablation notebook](TARES_Focused_Ablations_3Task_3Seed_1M_DualCell.ipynb). Compare full TARES with no gradient projection, a persistent auxiliary loss, Gaussian probe amplitudes, and uniform probe amplitudes. Match tasks and seeds across conditions.
- **Auxiliary-off control:** [Control notebook](TARES_Supported12_3Seed_1M_DualCell.ipynb). Run full TARES and the same implementation with the auxiliary loss disabled, on the matched task subset.

The [task manifest](paper_tasks.csv) defines task membership, hyperparameters, and reference flow settings. Each configuration uses seeds 0, 1, and 2 and one million updates. To run from the command line, see `python paper.py --help` and the preset in the linked notebook. Use the same preset, output directory, and code revision for `plan`, `run`, and `aggregate`. On separate benchmark environments, keep the output directory shared and select the appropriate `--suite`.

To summarize multiple completed runs, you can optionally select `aggregate`.
