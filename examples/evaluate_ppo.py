"""Evaluate an SB3 PPO+normalizer pair on explicit common cases."""
import argparse
import json
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=["pure", "pn_residual"], required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--normalizer", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--output", type=Path, required=True)
    parser.set_defaults(domain="aero")
    args = parser.parse_args()
    if not 1 <= args.episodes <= 1000:
        parser.error("--episodes must be between 1 and 1000")
    if args.output.exists():
        parser.error("--output already exists; use a new result path")
    import pickle
    import hashlib
    import numpy as np
    import torch
    from stable_baselines3 import PPO
    from frozen_expert_aero_env import make_test_env
    from frozen_expert_aero_env._loader import load_original
    torch.set_num_threads(1)
    model = PPO.load(args.model, device="cpu")
    model.policy.set_training_mode(False)
    with args.normalizer.open("rb") as f:
        norm = pickle.load(f)
    norm.training, norm.norm_reward = False, False
    audit = load_original("audit")
    norm_before = audit.digest(vars(norm.obs_rms))
    rows = []
    for case_id in range(args.episodes):
        env = make_test_env(args.domain, args.variant, case_id=case_id, strict_initial=True)
        try:
            obs, initial = env.reset()
            steps = 0
            while True:
                action, _ = model.predict(norm.normalize_obs(np.asarray(obs, dtype=np.float32)[None, :]), deterministic=True)
                obs, _, terminated, truncated, info = env.step(action[0])
                steps += 1
                if terminated or truncated:
                    rows.append({"case_id": case_id, "initial_sha256": initial["initial_sha256"],
                                 "steps": steps, "success": bool(info.get("done_goal", False)),
                                 "terminated": bool(terminated), "truncated": bool(truncated)})
                    break
        finally:
            env.close()
    assert audit.digest(vars(norm.obs_rms)) == norm_before, "Normalizer statistics changed"
    report = {"scope": "standalone_integration_evaluation_not_full_paper_acceptance",
              "domain": args.domain, "variant": args.variant, "band": "hard",
              "episodes": len(rows), "success_percent": 100 * sum(r["success"] for r in rows) / len(rows),
              "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
              "normalizer_sha256": hashlib.sha256(args.normalizer.read_bytes()).hexdigest(),
              "rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))

if __name__ == "__main__":
    main()
