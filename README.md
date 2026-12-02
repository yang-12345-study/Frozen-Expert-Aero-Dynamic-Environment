# Frozen Expert Aero Dynamic Environment

A standalone Gymnasium environment for one evader and two pursuers. This repository contains the **Aero Dynamic environment**, with **Pure** and **PN residual** control, scenario sampling, fixed-case testing, and optional PPO integration examples.

| Interface | Observation | Action |
|---|---|---|
| Pure | `float32 (38,)` | `float32 (2,)`, normalized to `[-1, 1]` |
| PN residual | `float32 (38,)` | `float32 (2,)`, normalized residual |

The observation dimension is **38 for both control variants**. PN is composed on the action side and adds no observation entries. The physical time step is 0.05 seconds and the maximum episode length is 2,000 steps.

## Install

Python 3.11 is recommended; Python 3.10 through 3.12 is supported. The environment needs only NumPy and Gymnasium; a GPU and PyTorch are optional.

```bash
git clone https://github.com/yang-12345-study/Frozen-Expert-Aero-Dynamic-Environment.git
cd Frozen-Expert-Aero-Dynamic-Environment
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell: .venv/Scripts/Activate.ps1
python -m pip install -r requirements-env.txt
python -m pip install -e .
```

## Training interface

```python
import numpy as np
from frozen_expert_aero_env import make_training_env

env = make_training_env(variant="pn_residual", band="medium", scenario_seed=0)
try:
    obs, info = env.reset(seed=0)
    assert obs.shape == (38,)
    obs, reward, terminated, truncated, info = env.step(np.zeros(2, np.float32))
finally:
    env.close()
```

Use `variant="pure"` for direct complete actions or `variant="pn_residual"` for PN plus a scaled learned residual. Both training interfaces use the same Pure (aggressive) reward weights; only the action parameterization differs. New independent comparisons default to Medium; the historical experts used Easy. Historical weights and results must be interpreted with their archived original training recipe.

Each training reset advances the scenario sampler. `scenario_seed` controls that sampler; `reset(seed=...)` seeds the base reset stream. Preserve both seeds and the full configuration for reproducibility. Observations and rewards are returned without a running normalizer.

## Fixed-case test interface

```python
from frozen_expert_aero_env import make_test_env

env = make_test_env(variant="pure", band="hard", case_id=0)
try:
    obs, info = env.reset()
    print(info["initial_sha256_matches"])
finally:
    env.close()
```

Each Easy/Medium/Hard bank contains 1,000 fixed cases, for 3,000 cases in this environment. Hard includes historical initial-state SHA references. Tests use a common Pure reward for both action variants. Success is **`info.get("done_goal", False)`**, rather than the generic `terminated` flag.

Hard resets verify historical initial SHA by default. Exact hashes depend on the numerical runtime. For an interface demonstration on another system, explicitly use `strict_initial=False` and retain the returned SHA match status. This does not count as exact historical replay. See [runtime and reproducibility](docs/runtime.md).

## Observation count

The goal and each of the two pursuers contribute eight features: distance (1), radial range rate (1), LOS unit vector (3), and LOS-rate vector (3). Evader pitch/yaw add two and actual accelerations add two.

**38 = 3 × 8 + 2 + 2 + 10.** Aero adds 10 entries: evader speed and air density (2), evader available acceleration limits (2), pursuer speeds (2), pursuer available lateral acceleration limits (2), lateral position and height relative to cruise altitude (2).

See the [indexed observation specification](docs/observation_space.md) for every entry and its scaling.

## Run examples

```bash
python examples/rollout.py --variant pure
python examples/rollout.py --variant pn_residual
python examples/rollout.py --mode test --report-initial-only
```

Optional PPO integration (install a CPU/CUDA build of PyTorch appropriate for your machine):

```bash
python -m pip install torch
python -m pip install -r requirements-training.txt
python examples/train_ppo.py --variant pure --steps 2048 --output outputs/example_pure
python examples/train_ppo.py --variant pn_residual --steps 2048 --output outputs/example_residual
```

The examples save the model, normalizer, and runtime metadata. They are short integration examples, not the full paper training budget or reported paper results. `examples/evaluate_ppo.py` evaluates a model together with its matching normalizer on the fixed Hard cases and requires exact initial SHA compatibility.

## Code and validation

- [Physical environment](src/frozen_expert_aero_env/_frozen/source/env/3d_aero/model1_pursuit_evasion_gym_3d_pure_rl_aero_h2500_aligned.py): dynamics, observation vector, actions, reward, and termination.
- [Training factory](src/frozen_expert_aero_env/training.py), [fixed-case testing](src/frozen_expert_aero_env/testing.py), and [PN action adapter](src/frozen_expert_aero_env/_common.py).
- [Casebanks](src/frozen_expert_aero_env/data/banks/) and [PN coefficients](src/frozen_expert_aero_env/_frozen/pn_control.py).
- [Source provenance](docs/source_provenance.json) and [file guide](docs/file_guide.md).
- [Release checks](docs/validation/release_checks.json).

```bash
python -m pip install -e '.[test]'
python -m pytest -q
python -m frozen_expert_aero_env.verify
# Strict historical replay compatibility; exits nonzero on any mismatch:
python -m frozen_expert_aero_env.verify --all-hard-initials --output outputs/initials.json
```

The CI requires interface/source parity tests and records historical hash compatibility separately as an artifact. A successful interface job does not imply that historical hashes matched. The original physics arithmetic is retained; source adaptations are described by the provenance manifest. Casebanks and initial references retain their original bytes.
