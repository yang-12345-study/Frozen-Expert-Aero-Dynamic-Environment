"""Run an interface demonstration using zero actions; no model or score claim."""
import argparse
import json
import numpy as np
from frozen_expert_aero_env import make_training_env, make_test_env

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=["pure", "pn_residual"], default="pn_residual")
    parser.add_argument("--mode", choices=["train", "test"], default="train")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--case-id", type=int, default=0)
    parser.add_argument("--report-initial-only", action="store_true", help="Test interface on a different runtime without asserting historical initial SHA")
    parser.set_defaults(domain="aero")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    env = (make_training_env(args.domain, args.variant, band="medium", scenario_seed=0)
           if args.mode == "train" else make_test_env(args.domain, args.variant, case_id=args.case_id,
                                                      strict_initial=not args.report_initial_only))
    try:
        obs, initial = env.reset(seed=0) if args.mode == "train" else env.reset()
        reward_sum, steps, info = 0.0, 0, {}
        for _ in range(args.steps):
            obs, reward, terminated, truncated, info = env.step(np.zeros(2, dtype=np.float32))
            reward_sum += float(reward)
            steps += 1
            if terminated or truncated:
                break
        print(json.dumps({"scope": "interface_demonstration_only_not_policy_evaluation",
                          "domain": args.domain, "variant": args.variant, "steps": steps,
                          "observation_shape": list(obs.shape), "reward_sum": reward_sum,
                          "done_goal": bool(info.get("done_goal", False)),
                          "initial": initial}, indent=2))
    finally:
        env.close()

if __name__ == "__main__":
    main()
