#!/usr/bin/env python3
"""파지가 성립한 에피소드만 골라 새 학습 데이터를 만든다.

`sort_episodes.py` 는 `task_success` 만 보고 796 개를 골랐다. 그 판정은
"그릇이 접시 위에 놓였는가" 만 묻고 "어떻게 옮겼는가" 는 묻지 않는다.
그래서 그리퍼가 한 번도 닫히지 않은 채 손목으로 눌러 끌고 간 에피소드가
28% 섞여 들어갔다. 그 로그는 이렇게 남아 있다.

    CLOSED width=0.0000  measured_fingers=[0.038288, 0.038479]
    grasp=close_did_not_execute(gap=76.8mm)

목표 폭은 0 인데 손가락이 각각 38.3 mm 에서 멈췄다. 최대 개도 80 mm 에서
거의 움직이지 않은 것이다. 그릇 지름이 약 132 mm 로 그리퍼가 감쌀 수 없으니,
한 손가락은 벽 안쪽 하나는 바깥쪽에 두고 벽을 집어야 하는데 파지 반경을
1.10 배로 잡은 탓에 둘 다 벽 바깥에 놓였다.

그런 에피소드에서 라벨은 "닫아라" 인데 화면 속 그리퍼는 열려 있다. 화면과
액션의 인과가 끊긴 데이터이므로 학습에서 빼는 것이 맞다.

판정은 각 에피소드 로그의 **마지막** `grasp=` 기록을 쓴다. 한 에피소드가
여러 번 시도할 수 있고, 앞에서 실패했어도 마지막에 물었으면 정상 파지로
끝난 것이기 때문이다.

    python3 select_grasped.py              # 집계만
    python3 select_grasped.py --apply      # 선별한 사본 생성
"""

import argparse
import glob
import re
import shutil
from collections import Counter
from pathlib import Path

SRC = Path("/home/user/isaac_libero/runs/ft_scripted_signed")
DST = Path("/home/user/isaac_libero/runs/ft_scripted_grasped")
LOGS = Path("/home/user/isaac_libero/runs/gen")

GOOD = "object_between_fingers"


def last_grasp(log: Path) -> str:
    """로그의 마지막 파지 판정."""
    try:
        text = log.read_text(errors="ignore")
    except OSError:
        return "로그없음"
    found = re.findall(r"grasp=([a-z_]+)", text)
    return found[-1] if found else "기록없음"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=SRC)
    parser.add_argument("--dst", type=Path, default=DST)
    parser.add_argument("--logs", type=Path, default=LOGS)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    files = sorted(glob.glob(f"{args.src}/task_*/*.npz"))
    if not files:
        print(f"npz 를 찾지 못했습니다: {args.src}")
        return 1

    verdicts = Counter()
    per_task: dict[str, list[int]] = {}
    keep: list[tuple[Path, str, str]] = []

    for path in files:
        source = Path(path)
        task = source.parent.name
        episode = source.stem.replace("rollout_", "")
        verdict = last_grasp(args.logs / task / episode / "episode.log")

        verdicts[verdict] += 1
        per_task.setdefault(task, [0, 0])
        per_task[task][0] += 1
        if verdict == GOOD:
            per_task[task][1] += 1
            keep.append((source, task, source.name))

    print("파지 판정")
    for verdict, count in verdicts.most_common():
        mark = "  <= 유지" if verdict == GOOD else ""
        print(f"  {verdict:26s} {count:4d}{mark}")
    print()

    print("task   전체 -> 유지   유지율")
    for task in sorted(per_task):
        total, kept = per_task[task]
        print(f"{task}  {total:4d} -> {kept:4d}   {100 * kept / max(total, 1):3.0f}%")
    print()

    total = len(files)
    print(f"에피소드 {total} -> {len(keep)}   ({100 * len(keep) / total:.0f}% 유지)")

    thin = [t for t, (a, b) in per_task.items() if b < 20]
    if thin:
        print(f"주의: 20 개 미만으로 줄어든 태스크 {', '.join(sorted(thin))}")

    if not args.apply:
        print("\n미적용. --apply 를 붙이면 선별한 사본을 만듭니다.")
        return 0

    steps = 0
    for source, task, name in keep:
        target = args.dst / task / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        steps += 1

    print(f"\n출력: {args.dst}   ({steps} 개 복사)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
