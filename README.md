# PRLEA core methods and comparison algorithms

- `enhanced.py` and `placement.py` implement dual-space candidate search, task ordering, processor assignment, and schedule adjustment.
- `core/` contains the task and energy models, evolutionary operators, policy inference, and autoencoders for task and processor sequences.
- `pmoe/` contains the perturbed mixture-of-experts policy, policy updates, schedule encoding and decoding, and joint search in the original and latent spaces.
- `pmoe/baselines/` contains one module per comparison algorithm: `ails_edts.py`, `rails_edts.py`, `lea_edts.py`, `ibga_edts.py`, `ils_edts.py`, `eheft_edts.py`. The package exports the shared time-budgeted runner.

## Installation

Use Python 3.11 and install the dependencies with `python -m pip install -r requirements.txt`.

## Core interfaces

`enhanced.RepairedTrial` takes a scheduling job, a policy, sequence and processor models, the instance number (`number`), the final reference fitness used by the policy for that job (`prior`), the Q-table (`q`), and the state matrix (`smatrix`). `core.search.Actor` takes three (weight, bias) pairs in network order. Use `pmoe.evolution.Trial` with `pmoe.networks.PMoE`.

## Running a comparison baseline

The method identifiers are `ails-edts`, `rails-edts`, `lea-edts`, `ibga-edts`, `ils-edts`, and `eheft-edts`. For AILS-EDTS and LEA-EDTS, pass the corresponding trained autoencoder in CPU evaluation mode as `model`. EHEFT-EDTS uses the shared initializer with a population of one. Supply your own job and, where needed, model weights.

For example, given a `pmoe.domain.Job` named `job`, run RAILS-EDTS with a 30-second wall-clock budget as follows. The budget includes initialization.

```python
import torch
from pmoe.baselines import run_baseline

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
trial = run_baseline("rails-edts", job, seed=0, population=20, seconds=30)
print(trial.best)
```
