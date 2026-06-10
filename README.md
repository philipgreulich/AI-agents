# AI Cancer Agents Terminal Gillespie

A command-line Python simulation of an evolving ecology of neural-network agents across synthetic task environments. Agents train on environment-specific data, are scored by task-appropriate metrics, and then experience ecological events such as death, migration, replication, mutation, and recruitment of resources. The script supports both a continuous-time Gillespie stochastic simulation algorithm (SSA) mode and a legacy discrete-time mode.

## Repository contents

- `AI_cancer_agents_terminal_gillespie.py` — main simulation script.
- Output files are generated in the working directory using the selected `--output-prefix` when applicable.

## Main features

- Multiple synthetic task types: regression, argmax classification, Gaussian-blob classification, and quadrant/orthant classification.
- Neural-network agents implemented with TensorFlow/Keras.
- Evolutionary/ecological dynamics over model architectures and environment carrying capacities.
- Optional random initial architectures using the same architecture design space used by mutation.
- Continuous-time Gillespie SSA mode by default, with a legacy fixed-step mode available.
- Optional two-parameter sweeps.
- CSV summaries and PDF plots for terminal metrics, time courses, learning curves, architecture distributions, and classification learning diagnostics.
- Thread caps and headless plotting defaults intended to make runs safer on shared/HPC systems.

## Requirements

The script requires Python 3 and the following Python packages:

```bash
numpy
pandas
matplotlib
seaborn
tensorflow
```

A typical installation command is:

```bash
python -m pip install numpy pandas matplotlib seaborn tensorflow
```


## Quick start

Run with the built-in defaults:

```bash
python AI_cancer_agents_terminal_gillespie.py
```

Run a shorter Gillespie simulation with a custom output prefix:

```bash
python AI_cancer_agents_terminal_gillespie.py --tmax 10 --sample-dt 1 --output-prefix demo
```

Run the legacy discrete-time engine:

```bash
python AI_cancer_agents_terminal_gillespie.py --no-gillespie --iterations 20 --output-prefix discrete_demo
```

Disable plot generation:

```bash
python AI_cancer_agents_terminal_gillespie.py --no-plots
```

## Command-line options

### Simulation mode

- `--gillespie` / `--no-gillespie` — choose continuous-time SSA mode or legacy discrete-time mode.
- `--tmax` — Gillespie time horizon. If omitted, the code resolves it from `--iterations`.
- `--sample-dt` — sampling interval for Gillespie time-course outputs.
- `--iterations` — number of fixed steps in legacy discrete-time mode, and fallback horizon for Gillespie mode.

### Ecology and selection

- `--alpha` — selection scaling parameter.
- `--mutation-rate` — rate/probability controlling architecture mutation events.
- `--migration-rate` — rate/probability controlling movement between environments.
- `--recruit-prob` — probability controlling recruitment events.
- `--r0` — baseline ecological rate parameter.
- `--K0` — total carrying-capacity budget.
- `--Kistart` — initial carrying capacity assigned to each environment.
- `--dK` — carrying-capacity increment used in recruitment/resource transfer.
- `--rmse-mid` — midpoint used by the performance-to-selection mapping. If omitted, the script resolves a value from `alpha`.

### Problem size and task construction

- `--n-agents` — initial total number of agents.
- `--nenv` — number of environments.
- `--env-type` — preset environment type: `random`, `classification_only`, or `classification_and_regression`.
- `--env-scheme` — lower-level environment scheme override.
- `--x-size` — input dimensionality.
- `--y-size` — output dimensionality.
- `--ndata` — number of data points per environment.
- `--output-noise` — synthetic output noise level.

### Learning and architecture

- `--epochs-per-K` — agents train for `epochs_per_K * environment.K` epochs during a learning cycle.
- `--random-initial-architecture` — initialise agents with random architecture choices.
- `--fixed-initial-architecture` — force deterministic initial architectures.
- `--init-layer-max` — maximum number of hidden layers for random initial architectures.
- `--inherit-weights` / `--no-inherit-weights` — control whether replicated agents inherit model weights where supported.

### Reproducibility and outputs

- `--seed` — random seed used for Python, NumPy, and TensorFlow RNGs.
- `--output-prefix` — prefix for output files.
- `--no-plots` — skip PDF plot generation.
- `--run-repeats` — number of independent repeats for ordinary non-sweep runs; repeated outputs are averaged where implemented.

### Parameter sweeps

- `--sweep` — run a two-parameter sweep instead of a single repeated run.
- `--sweep-x`, `--sweep-y` — names of parameters to vary.
- `--sweep-x-grid`, `--sweep-y-grid` — comma-separated numerical values for each sweep axis.
- `--sweep-repeats` — number of repeats per sweep grid point.

Example:

```bash
python AI_cancer_agents_terminal_gillespie.py   --sweep   --sweep-x alpha --sweep-x-grid 0,0.5,1   --sweep-y mutation_rate --sweep-y-grid 0,0.01,0.05   --sweep-repeats 3   --output-prefix sweep_demo
```

## Outputs

Depending on run mode and options, the script writes CSV summaries and PDF plots such as:

- terminal agent metrics;
- run-level summaries;
- task-stratified summaries;
- population and carrying-capacity time courses;
- learning-event error curves;
- architecture frequency distributions;
- multi-task architecture metrics;
- classification epoch accuracy-gap summaries;
- sweep summary tables.

Exact filenames are controlled by the code path and the selected `--output-prefix`.

## Reproducibility notes

- The script sets common numerical-library and TensorFlow thread environment variables to `1` before importing TensorFlow. This is helpful on shared machines and HPC systems.
- Matplotlib uses the non-interactive `Agg` backend, so plots can be generated without a display server.
- Use `--seed` and record the final configuration printed by the script for reproducible runs.

## Development notes

- The code is currently a single-file command-line program rather than a packaged Python module.
- If turning this into a larger repository, useful additions would include:
  - `requirements.txt` or `pyproject.toml`;
  - a small smoke-test configuration;
  - example output in a separate directory;
  - continuous-integration checks that run `python -m py_compile` and a short no-plot simulation.

## License

No licence file is included here. Before publishing on GitHub, add a licence appropriate for your intended reuse policy, for example MIT, BSD-3-Clause, Apache-2.0, or a more restrictive research-code licence.
