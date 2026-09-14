# Fine-tuning OpenVLA on scripted demonstrations in Isaac Sim

> Research conducted at the System Intelligence Laboratory, Soonchunhyang University.

[English](README.md) | [한국어](README_ko.md)

`openvla/openvla-7b-finetuned-libero-spatial` scores **84.4%** on LIBERO-Spatial
in MuJoCo and **8.6%** in Isaac Sim 6.0.1. Earlier work in this series showed
that a large share of that gap belongs to the evaluation harness rather than the
policy: changing only the termination rules raised the score to 17.6%.

Closing the rest requires re-training on Isaac observations, which requires
demonstration data. This repository documents an attempt to generate that data
**inside Isaac Sim by motion planning**, and why it failed.

## Result

1,000 episodes were generated with a scripted trajectory generator; 796 passed
the success test and were used for training. Three fine-tuning runs followed.

| Run | task_success | grasp-accompanied | first-attempt accuracy |
|---|---:|---:|---:|
| zero-shot v13 | 84 / 500 · 16.8% | 63 · 12.6% | 77% |
| fine-tuned 591ep (replay + rollout) | 86 / 500 · 17.2% | 80 · 16.0% | 77% |
| **fine-tuned 796ep (scripted)** | **37 / 500 · 7.4%** | **12 · 2.4%** | **70%** |

Every metric got worse. **This is not a limitation of the model** — the same
checkpoint and the same LoRA settings produce 16.0% grasp-accompanied success on
human-derived data and 2.4% on ours. The difference is entirely in the data.

![Stage-wise passes](figures/a1_stage_en.png)

Everything up to grasping is normal; lifting collapses. 185 episodes grasped the
bowl and only 17 lifted it. The cause is visible in the training data.

![Action distribution](figures/a2_action_en.png)

The median z-axis action is **0 bins** — below the smallest step the model can
express. The generator moved one axis at a time, leaving 53% of z commands
exactly zero, so the policy never learned the millimetre-scale rises a lift
requires.

## Five causes

All five arose while generating and converting the data for this experiment.
They do not affect the benchmarks published in the earlier repositories.

| # | Cause | Where it arose | Status |
|---|---|---|---|
| 1 | no-op frames, 27% | Generator's pause segments | **fixed** |
| 2 | Bimodal action distribution | Generator's axis-separated motion | open |
| 3 | Gripper convention 0/1 | npz → RLDS conversion | **fixed** |
| 4 | Demonstrations without a grasp, 28% | Grasp radius and selection criterion | open |
| 5 | Language grounding damage | 796 repetitions of one fixed layout | open |

Tracing these also exposed two limitations of the evaluation tooling, which did
not cause this failure but apply to every benchmark figure in the series. They
are treated separately in chapter 7 of the analysis.

## Documents

| File | Contents |
|---|---|
| [`root_cause_analysis.md`](root_cause_analysis.md) | Full analysis: the five causes, evidence, excluded hypotheses. **Start here** |
| [`원인분석.md`](원인분석.md) | Korean version of the above |
| [`개선_방법론.md`](개선_방법론.md) | Improvement plan: target metrics, generator redesign, decision points |

## Scripts

See [`scripts/README.md`](scripts/README.md) for what each one does and when to
run it.

| File | Purpose |
|---|---|
| `check_inference_path.py` | Verify that the inference path reproduces training conditions. **Run before training** |
| `filter_noop.py` | Remove no-op frames (cause 1) |
| `fix_gripper_convention.py` | Convert the gripper channel 0/1 → −1/+1 (cause 3) |
| `select_grasped.py` | Keep only episodes where a real grasp occurred (cause 4) |
| `recount_with_grasp.py` | Recount past benchmarks requiring a grasp, without re-running |

## What this series has established

- A large share of a reported sim-to-sim gap can belong to the evaluation
  harness. Termination rules alone moved 9.6% to 17.6%.
- The bottleneck is contact, not perception. Target selection, approach and
  pre-grasp alignment pass above 95%; insertion and contact pass 55.6%.
- Synthetic demonstrations are viable in principle — Qwen-VLA pretrains on
  359,848 IsaacLab trajectories — but the generator's design decides whether the
  data teaches anything. Ours did not.
- Offline metrics do not predict closed-loop success. L1 loss fell to a third
  while the success rate stayed at zero.

## Related repositories

| Stage | Repository |
|---|---|
| MuJoCo baseline | [Libero-Spatial-MuJoCo-Baseline](https://github.com/bbiyak12e/Libero-Spatial-MuJoCo-Baseline) |
| Isaac Sim port | [Libero-Spatial-IsaacSim](https://github.com/bbiyak12e/Libero-Spatial-IsaacSim) |
| S0–S10 failure analysis | [Libero-Failure-Analysis-IsaacSim](https://github.com/bbiyak12e/Libero-Failure-Analysis-IsaacSim) |
| Harness tuning | [Libero-Harness-Tuning-IsaacSim](https://github.com/bbiyak12e/Libero-Harness-Tuning-IsaacSim) |
| Prompt A/B | [Libero-Prompt-AB-IsaacSim](https://github.com/bbiyak12e/Libero-Prompt-AB-IsaacSim) |
| Evaluation and fine-tuning | [Libero-Evaluation-and-Finetuning](https://github.com/bbiyak12e/Libero-Evaluation-and-Finetuning) |
| Fine-tuning results | [Finetuned-Franka-OpenVLA-in-IsaacSim](https://github.com/bbiyak12e/Finetuned-Franka-OpenVLA-in-IsaacSim) |

## References

- OpenVLA — [repository](https://github.com/openvla/openvla) · [paper](https://arxiv.org/abs/2406.09246)
- LIBERO — [repository](https://github.com/Lifelong-Robot-Learning/LIBERO)
- OpenVLA-OFT — [paper](https://arxiv.org/abs/2502.19645)
- VLAct — [repository](https://github.com/starVLA/VLAct)
- Isaac Lab Mimic — [documentation](https://isaac-sim.github.io/IsaacLab/main/source/overview/imitation-learning/teleop_imitation.html)

## License

MIT
