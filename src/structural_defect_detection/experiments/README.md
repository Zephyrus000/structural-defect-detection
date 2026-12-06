# Experiments

| Module | Responsibility |
| --- | --- |
| [runner.py](runner.py) | Bind a model, dataset, losses, and checkpoint identity to one train or evaluation run |
| [sweep.py](sweep.py) | Expand a sweep plan, execute deterministic shards, and aggregate results |
| [reporting.py](reporting.py) | Write training curves and a text validation summary for Studio 7 and MLOps |

Use `ExperimentRunner(config).run(...)` for a single run, or `sdd sweep plan`, `sdd sweep run`, and `sdd sweep collect` for batches. A run directory contains the resolved config, data report, history, state, and checkpoints. Use the compatible resolved settings and dataset when resuming.
