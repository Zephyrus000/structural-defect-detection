# Segmentation losses

| Module | Responsibility |
| --- | --- |
| [composite.py](composite.py) | Combine Dice, focal, and the selected topology objectives |
| [distillation.py](distillation.py) | Supervise a student with binary teacher logits or cached per-class scores |
| [light_topology.py](light_topology.py) | Compute soft clDice and Euler-curve objectives |
| [topology.py](topology.py) | Compute persistent homology pairings with GUDHI and apply the differentiable penalty |

The experiment YAML selects and weights the objectives. Labels and validity masks control which pixels contribute. Teacher settings live under `training.distillation`.
