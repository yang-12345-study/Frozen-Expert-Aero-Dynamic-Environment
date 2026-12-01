"""Minimal integration example, not the full paper training/recovery pipeline."""
import argparse
import json
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=["pure", "pn_residual"], default="pure")
    parser.add_argument("--band", choices=["easy", "medium"], default="medium")
    parser.add_argument("--steps", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("outputs/example_ppo"))
    parser.set_defaults(domain="aero")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    import numpy as np
    import torch
    import gymnasium
    import stable_baselines3
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from frozen_expert_aero_env import make_training_env
    from frozen_expert_aero_env.verify import verify_sources

    torch.set_num_threads(1)
    env = DummyVecEnv([lambda: Monitor(make_training_env(args.domain, args.variant, band=args.band,
                                                         scenario_seed=args.seed), str(args.output / "monitor.csv"))])
    env = VecNormalize(env, norm_obs=True, norm_reward=True, gamma=0.999)
    try:
        model = PPO("MlpPolicy", env, n_steps=256, batch_size=64, n_epochs=2,
                    policy_kwargs={"net_arch": {"pi": [256, 256], "vf": [256, 256]}},
                    seed=args.seed, device="cpu", verbose=1)
        model.learn(total_timesteps=args.steps)
        model.save(args.output / "model.zip")
        env.save(args.output / "normalizer.pkl")
        report = {"scope": "integration_example_only_not_paper_training_recipe",
                  "domain": args.domain, "variant": args.variant, "band": args.band, "seed": args.seed,
                  "requested_steps": args.steps, "actual_steps": model.num_timesteps,
                  "normalizer_required": True, "source_verification": verify_sources(),
                  "runtime": {"numpy": np.__version__, "torch": torch.__version__,
                              "gymnasium": gymnasium.__version__, "sb3": stable_baselines3.__version__}}
        (args.output / "example_run.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    finally:
        env.close()

if __name__ == "__main__":
    main()
