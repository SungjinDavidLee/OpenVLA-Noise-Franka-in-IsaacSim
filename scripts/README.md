# Scripts

Five scripts. Four repair a specific defect in the training data; one is a
diagnostic that should run before any training.

Paths default to the layout used in this project
(`/home/user/isaac_libero/runs/...`) and can be overridden with arguments.
Every script is read-only unless `--apply` is passed.

---

## Execution order

```
check_inference_path.py     before training — is the pipeline faithful?
        │
filter_noop.py              remove frames where nothing happened
        │
fix_gripper_convention.py   0/1 → −1/+1
        │
select_grasped.py           keep only episodes with a real grasp
        │
   RLDS conversion → training → benchmark
        │
recount_with_grasp.py       recount results requiring a grasp
```

---

## `check_inference_path.py`

**Run this before training.** It is the cheapest check in the set and would have
saved two training runs in this project.

The OpenVLA repository recommends feeding the model the images it was fine-tuned
on, instead of the robot, and comparing its predictions against the labels. If
the numbers match the training log, the inference path is faithful and the
problem lies in the data; if they do not, no amount of data work will help.

Two things are compared.

| Check | What a failure means |
|---|---|
| **preprocessing** | The server returns the image it fed the model. Any pixel difference from the training NPZ is a crop, resize or colour-space mismatch |
| **action** | Mean absolute error against the label. An order of magnitude worse than the training l1_loss points at the unnorm key or the gripper convention |

```bash
python3 check_inference_path.py \
  --episode /home/user/isaac_libero/runs/gen/task_00/episode_000 \
  --npz     /home/user/isaac_libero/runs/ft_scripted/task_00/rollout_episode_000.npz \
  --server  http://127.0.0.1:8000
```

In this project it reported `pixel MAE 0.00` and `gripper agreement 8%`, which
isolated cause 3 immediately.

---

## `filter_noop.py`

**Cause 1 — no-op frames.**

OpenVLA's LIBERO preprocessing drops every transition whose action is a no-op,
and the paper states the step is crucial: without it the model imitates no-ops
and freezes at certain states during evaluation. The public datasets carry the
`_no_noops` suffix for this reason.

The test is OpenVLA's own, both halves of it:

```
(1) every action dimension except the gripper is near zero, and
(2) the gripper command equals the previous step's
```

The second half matters — filtering on (1) alone would remove the frames where
the robot is still but opening or closing its gripper, and those are what teach
a policy when to close.

```bash
python3 filter_noop.py            # tally only
python3 filter_noop.py --apply    # write the filtered copy
```

In this project: 89,057 → 65,937 steps, 796 episodes retained.

---

## `fix_gripper_convention.py`

**Cause 3 — inverted gripper labels.**

`dataset_statistics.json` carries `mask[-1] = false`, so the gripper channel
skips normalisation and reaches the action tokeniser exactly as written. The
tokeniser bins over [−1, 1], so labels written as 0/1 land on the wrong tokens
entirely: `1` maps to the pretrained token for *close*, and `0` to a middle
token the pretraining never used.

The mapping is `g' = 1 − 2g`, sending 1 → −1 (open) and 0 → +1 (close).

```bash
python3 fix_gripper_convention.py
python3 fix_gripper_convention.py --apply
```

The script refuses to touch data that is already signed and verifies that the
count of open frames is unchanged.

---

## `select_grasped.py`

**Cause 4 — demonstrations that never grasped.**

`sort_episodes.py` selected episodes by `task_success` alone, which asks only
whether the bowl ended on the plate and never how it got there. Episodes where
the gripper never closed — the wrist pressed the bowl and dragged it — passed
that test and entered training.

The verdict used here is the **last** `grasp=` record in each episode log. An
episode may attempt several times, and one that failed early but held on its
final attempt did end with a proper grasp.

```bash
python3 select_grasped.py
python3 select_grasped.py --apply
```

In this project: 796 → 577 episodes. The per-task retention is highly uneven
(task 9 retained 0 of 65), which surfaced the support-height problem.

---

## `recount_with_grasp.py`

**Diagnostic, applies to all past runs.**

The success criterion looks only at the outcome, so an episode that pressed and
dragged the bowl counts the same as one that lifted it. This script reads the
last `grasp=` record from each episode log and reports two numbers side by side.

```bash
python3 recount_with_grasp.py --roots /home/user/LIBERO/experiments/*
python3 recount_with_grasp.py --roots <one-run> --detail
```

Runs predating v1.3 have no `grasp=` marker; they are reported as
`instrumentation missing` rather than counted as zero.

In this project every run came out inflated by 15–25%.
