#!/usr/bin/env python3
"""Rewrite the gripper channel from 0/1 into the pretrained -1/+1 convention.

The dataset builder stored the gripper the way the HTTP server reports it:
0 means close and 1 means open. That is the right convention for the wire --
it is what the runner reads and flips before env.step -- but it is the wrong
convention for a training label, and the two got conflated.

`dataset_statistics.json` carries mask[-1] = False, so the gripper channel skips
normalisation entirely and reaches the action tokeniser exactly as written. The
tokeniser bins over [-1, 1]. Our labels therefore land like this:

    our 1 ("open")   -> bin 255  = the pretrained token for CLOSE
    our 0 ("close")  -> bin 128  = a middle token the pretraining never used

So every demonstration taught the model to close where it should open, and to
emit a meaningless token where it should close. The inference-path check makes
this visible: feeding the model its own training frames, the predicted gripper
matched the label on 1 of 12 sampled steps, and the mismatches were not random
but segment-aligned -- inverted throughout the approach, inverted throughout the
carry.

The datasets that scored 17.2% do not have this problem. Their replay and
rollout episodes carry -1/+1, the convention the LIBERO demonstrations use and
the one the checkpoint was pretrained on.

The mapping is g' = 1 - 2g, which sends 1 -> -1 (open) and 0 -> +1 (close).

    python3 fix_gripper_convention.py             # dry run
    python3 fix_gripper_convention.py --apply
"""

import argparse
import glob
from pathlib import Path

import numpy as np

SRC = Path("/home/user/isaac_libero/runs/ft_scripted_no_noops")
DST = Path("/home/user/isaac_libero/runs/ft_scripted_signed")


def convert(gripper: np.ndarray) -> np.ndarray:
    """0/1 (0=close, 1=open) -> -1/+1 (-1=open, +1=close)."""
    return 1.0 - 2.0 * gripper


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=SRC)
    parser.add_argument("--dst", type=Path, default=DST)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    files = sorted(glob.glob(f"{args.src}/task_*/*.npz"))
    if not files:
        print(f"no npz under {args.src}")
        return 1

    episodes = steps = 0
    before_vals: set[float] = set()
    after_vals: set[float] = set()
    open_before = open_after = 0

    for path in files:
        source = Path(path)
        with np.load(source, allow_pickle=True) as data:
            fields = {key: data[key] for key in data.files}

        actions = np.asarray(fields["action"], dtype=np.float32)
        gripper = actions[:, 6]

        if gripper.min() < -0.5:
            print(f"already signed, skipping: {source.name}")
            continue

        before_vals.update(np.round(np.unique(gripper), 3).tolist())
        # In the source convention 1 is open; in the target convention -1 is.
        open_before += int(np.sum(gripper > 0.5))

        actions[:, 6] = convert(gripper)
        after_vals.update(np.round(np.unique(actions[:, 6]), 3).tolist())
        open_after += int(np.sum(actions[:, 6] < 0.0))

        episodes += 1
        steps += len(actions)

        if not args.apply:
            continue

        fields["action"] = actions
        target = args.dst / source.parent.name / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, **fields)

    print(f"에피소드 {episodes}   스텝 {steps}")
    print(f"변환 전 값 {sorted(before_vals)}  ->  변환 후 {sorted(after_vals)}")
    print(f"열린 프레임 {open_before} -> {open_after}   (같아야 함)")
    if open_before != open_after:
        print("!! 열림/닫힘 개수가 바뀌었습니다. 변환을 확인하세요.")
        return 1
    if not args.apply:
        print("\n미적용. --apply 를 붙이면 변환한 사본을 만듭니다.")
    else:
        print(f"출력: {args.dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
