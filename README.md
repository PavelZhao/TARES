# TARES

## Environment and installation

Use Linux with [CUDA-enabled PyTorch 2.5 or newer](https://pytorch.org/get-started/locally/). For OGBench, install the 1.1 series in the environment that will run the OGBench experiments:

~~~sh
python -m pip install numpy jupyterlab "ogbench==1.1.*"
~~~

For D4RL, use a separate environment if needed. Follow the [D4RL installation instructions](https://github.com/Farama-Foundation/D4RL#installation) for Gym and `mujoco-py`; use NumPy 1.26 and Cython 0.29 in that environment. Obtain the benchmark datasets through their respective packages.

## Run experiments

From the repository root, open the corresponding notebook, set `ACTION = "run"`, select `SUITE = "ogbench"` or `"d4rl"` according to the environment, and run the cells. If using separate environments, point them at the same absolute output directory.

- **Benchmarks:** [Benchmark notebook](TARES_Table1.ipynb) trains and evaluates on state-based OGBench and D4RL tasks.
- **Component ablations:** [Ablation notebook](TARES_Focused_Ablations_3Task_3Seed_1M_DualCell.ipynb) compares full TARES with no gradient projection, a persistent auxiliary loss, Gaussian amplitudes, and uniform amplitudes.
- **Auxiliary-loss control:** [Matched control notebook](TARES_Supported12_3Seed_1M_DualCell.ipynb) compares full TARES with the same implementation with the auxiliary loss disabled.

For example, select the OGBench suite in the benchmark notebook. The linked preset runs one million updates for seeds 0, 1, and 2; task-specific settings, including discount and flow integration steps, are loaded from [the task configuration](paper_tasks.csv). Use `python paper.py --help` to run the same presets from the command line.
