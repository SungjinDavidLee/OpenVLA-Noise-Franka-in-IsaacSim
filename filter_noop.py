#!/usr/bin/env python3
"""Remove no-op frames from the scripted-demonstration dataset.

OpenVLA's LIBERO preprocessing drops every transition whose action is a no-op,
and the paper is explicit about why: the step "is crucial for highly expressive
single-step policies such as OpenVLA, which otherwise learn to imitate these
no-op actions and consequently freeze indefinitely at certain states during
evaluation." The public datasets carry the suffix _no_noops for this reason.

Our episodes were already filtered at the episode level -- only the 796 the
evaluator passed were kept -- but not at the frame level, and the two are
different things. The scripted generator holds the arm still for 26 steps while
the fingers close and 14 more while they open, so 27% of the frames in the
successful episodes are frames where nothing happens. The 591-episode dataset
that scored 17.2% measures 0% by the same test; the 796-episode dataset that
scored 0/500 measures 27%.

The test is OpenVLA's, both halves of it:

    (1) every action dimension except the gripper is near zero, and
    (2) the gripper command equals the previous step's.

The second half matters. Their own comment: "Naively filtering out actions with
just criterion (1) is not good because you will remove actions where the robot
is staying still but opening/closing its gripper" -- and those are precisely the
frames that teach a policy when to close.

    python3 filter_noop.py            # dry run, prints the tally
    python3 filter_noop.py --apply
"""

import argparse
import glob
from pathlib import Path

import numpy as np

SRC = Path("/home/user/isaac_libero/runs/ft_scripted")
DST = Path("/home/user/isaac_libero/runs/ft_scripted_no_noops")

# OpenVLA's threshold.
THRESHOLD = 1e-4


def noop_mask(actions: np.ndarray) -> np.ndarray:
    """True where the frame is a no-op by OpenVLA's two-part test."""
    near_zero = np.all(np.abs(actions[:, :6]) < THRESHOLD, axis=1)

    gripper = actions[:, 6]
    same_gripper = np.ones(len(actions), dtype=bool)
    same_gripper[1:] = np.abs(np.diff(gripper)) < THRESHOLD
    # The first frame has no predecessor; keep it either way, since it carries
    # the episode's initial observation.
    same_gripper[0] = False

    return near_zero & same_gripper


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=SRC)
    parser.add_argument("--dst", type=Path, default=DST)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    before = after = episodes = dropped_all = 0
    per_task: dict[str, list[int]] = {}

    for path in sorted(glob.glob(f"{args.src}/task_*/*.npz")):
        source = Path(path)
        with np.load(source, allow_pickle=True) as data:
            fields = {key: data[key] for key in data.files}

        actions = np.asarray(fields["action"], dtype=np.float32)
        keep = ~noop_mask(actions)

        before += len(actions)
        after += int(keep.sum())
        episodes += 1
        task = source.parent.name
        per_task.setdefault(task, [0, 0])
        per_task[task][0] += len(actions)
        per_task[task][1] += int(keep.sum())

        # An episode that loses almost everything is not worth keeping: there is
        # no trajectory left to imitate.
        if keep.sum() < 5:
            dropped_all += 1
            continue

        if not args.apply:
            continue

        for key in ("image", "action", "state"):
            if key in fields and len(np.shape(fields[key])) >= 1:
                if len(fields[key]) == len(keep):
                    fields[key] = fields[key][keep]

        target = args.dst / task / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, **fields)

    print("task      스텝 전 -> 후    유지율")
    for task in sorted(per_task):
        b, a = per_task[task]
        print(f"{task}  {b:7d} -> {a:6d}   {100 * a / max(b, 1):3.0f}%")
    print()
    print(f"에피소드 {episodes}  (5 스텝 미만으로 남은 것 {dropped_all})")
    print(f"스텝 {before} -> {after}   no-op {100 * (before - after) / max(before, 1):.0f}% 제거")
    if not args.apply:
        print("\n미적용. --apply 를 붙이면 필터링한 사본을 만듭니다.")
    else:
        print(f"출력: {args.dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
