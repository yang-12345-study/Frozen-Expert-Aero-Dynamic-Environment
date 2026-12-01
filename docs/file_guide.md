# File guide

| Path | Purpose |
|---|---|
| `pyproject.toml` | Independently installable package and optional dependencies |
| `requirements-env.txt` | Pinned environment dependencies |
| `requirements-training.txt` | Optional SB3 training dependencies |
| `src/frozen_expert_aero_env/training.py` | Pure/PN residual training factory; Medium default |
| `src/frozen_expert_aero_env/testing.py` | Fixed-case testing, common reward, strict historical SHA |
| `src/frozen_expert_aero_env/_common.py` | Domain validation and PN action composition |
| `src/frozen_expert_aero_env/_frozen/source/env/` | This domain's complete physics implementation |
| `src/frozen_expert_aero_env/_frozen/source/sns_base_env.py` | Reward variants and scenario geometry sampling |
| `src/frozen_expert_aero_env/_frozen/pn_control.py` | PN commands and residual scaling |
| `src/frozen_expert_aero_env/_frozen/audit_utils.py` | Historical state serialization and hashing |
| `src/frozen_expert_aero_env/_frozen/external_env.py` | Archived reference adapter for parity checks |
| `src/frozen_expert_aero_env/_frozen/reward_trace.py` | Reference reward-component diagnostics |
| `src/frozen_expert_aero_env/data/banks/` | Three 1,000-case banks and one Hard initial SHA reference |
| `src/frozen_expert_aero_env/data/source_manifest.json` | Integrity hashes of shipped simulation sources and cases |
| `docs/source_provenance.json` | Original and shipped file hashes; translation provenance |
| `docs/validation/` | Actual release test reports |
| `examples/` | Rollout, short PPO training, and fixed-case PPO evaluation |
| `tests/` | Real trajectories, PN composition, reward parity, and fixed-case reset tests |

Case fields include case_id, pair_case_id, difficulty band, scenario_seed, and reset_seed. Noise-related metadata in a casebank does not automatically enable a noise wrapper. The short PPO example saves its model and normalizer; full experiment training, recovery, and checkpoint histories are separate assets.
