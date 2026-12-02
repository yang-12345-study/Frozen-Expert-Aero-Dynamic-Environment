# Runtime and reproducibility

The environment dependencies are NumPy 1.26.0 and Gymnasium 1.2.3. Python 3.11 is recommended; package metadata supports Python 3.10-3.12. PyTorch and Stable-Baselines3 are needed only for the optional PPO examples.

Historical reference cases were generated on a specific Linux numerical runtime. Differences in system math libraries, Python builds, and NumPy implementations can change the final bits of trigonometric calculations and therefore complete initial-state SHA values. Matching package version numbers alone is insufficient to prove bitwise historical replay.

`make_test_env` verifies Hard initial SHA by default and raises an error if the reference does not match. `strict_initial=False` is an explicit interface-demonstration setting; its return values still record expected/actual SHA and match status. Never overwrite casebanks or expected hashes to hide a runtime mismatch.

CI makes source integrity and real-trajectory parity mandatory. It also executes all 1,000 historical Hard initial checks, preserving the report and process outcome as an informational compatibility diagnostic. That diagnostic may fail on a hosted runner; a green interface job is not a claim that the historical hashes passed.

Historical frozen experts used Easy. New independent Pure/residual comparisons use Medium by default. Training and testing both use shared Pure reward weights for the Pure and PN residual action interfaces. The environment returns raw scaled observations; trained models must use their matching running normalizer.

No GPU, pretrained checkpoint, private server path, selector, or switching policy is required to install or run this environment. The base simulator has no graphical renderer.
