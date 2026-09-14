#!/usr/bin/env python3
"""과거 벤치마크를 파지 조건을 넣어 다시 센다. 재실행이 필요 없다.

지금의 성공 조건은 결과만 본다.

    그릇이 접시 유효 영역 안에 있는가
    접시 support height 에 안정적으로 놓였는가
    그리퍼가 열리고 4 cm 이상 이탈했는가

"어떻게 옮겼는가" 가 빠져 있어서, 손목으로 눌러 끌고 가도 통과한다. 실제로
규약 수정 실행에서 성공한 세 건이 모두 `closed_on_empty_space` 로 끝났다.
한 번도 그릇을 잡지 않고 성공 판정을 받은 것이다.

이 스크립트는 각 에피소드 로그의 마지막 `grasp=` 기록을 읽어 두 수치를
나란히 낸다.

    task_success        지금까지 쓰던 값
    파지 동반 성공       object_between_fingers 로 끝난 성공만

두 값의 차이가 각 실행이 얼마나 "눌러서 옮긴" 성공을 포함했는지를 보여준다.
MuJoCo 기준선과 v13 까지 같은 기준으로 다시 세야 비교가 성립한다.

    python3 recount_with_grasp.py --roots /home/user/LIBERO/experiments/*
"""

import argparse
import re
from collections import Counter
from pathlib import Path

GOOD = "object_between_fingers"
SUCCESS_MARK = re.compile(r"SUCCESS\]\s*task")
GRASP = re.compile(r"grasp=([a-z_]+)")


def scan(root: Path) -> dict | None:
    logs = sorted(root.rglob("episode.log"))
    if not logs:
        return None

    total = success = grasped = unknown = 0
    verdicts = Counter()

    for log in logs:
        try:
            text = log.read_text(errors="ignore")
        except OSError:
            continue
        total += 1
        if not SUCCESS_MARK.search(text):
            continue
        success += 1
        found = GRASP.findall(text)
        if not found:
            # v1.3 이전 실행에는 grasp= 마커가 없다. 파지 실패가 아니라
            # 계측이 없는 것이므로 0 으로 세면 안 된다.
            unknown += 1
            verdicts["계측없음"] += 1
            continue
        last = found[-1]
        verdicts[last] += 1
        if last == GOOD:
            grasped += 1

    return {
        "name": root.name, "total": total,
        "success": success, "grasped": grasped,
        "unknown": unknown, "verdicts": verdicts,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roots", nargs="+", type=Path, required=True)
    parser.add_argument("--detail", action="store_true",
                        help="실행마다 파지 판정 내역을 함께 출력")
    args = parser.parse_args()

    rows = []
    for root in args.roots:
        if not root.is_dir():
            continue
        result = scan(root)
        if result and result["total"]:
            rows.append(result)

    if not rows:
        print("episode.log 를 가진 실행을 찾지 못했습니다.")
        return 1

    width = max(len(r["name"]) for r in rows)
    print(f"{'실행':<{width}}   {'에피소드':>7} {'성공':>7} {'파지동반':>9}  {'차이':>6}")
    print("─" * (width + 36))

    for r in sorted(rows, key=lambda x: x["name"]):
        n, s, g, u = r["total"], r["success"], r["grasped"], r["unknown"]
        if s and u == s:
            # 성공한 에피소드 전부에 계측이 없으면 판단할 수 없다.
            print(f"{r['name']:<{width}}   {n:7d} "
                  f"{s:4d} ({100*s/n:4.1f}%) "
                  f"{'계측없음':>9}  {'-':>6}")
            continue
        mark = f"{s - g - u:6d}"
        note = f"  (계측없음 {u})" if u else ""
        print(f"{r['name']:<{width}}   {n:7d} "
              f"{s:4d} ({100*s/n:4.1f}%) "
              f"{g:4d} ({100*g/n:4.1f}%) "
              f"{mark}{note}")

    if args.detail:
        print()
        for r in sorted(rows, key=lambda x: x["name"]):
            if not r["verdicts"]:
                continue
            inner = "  ".join(f"{k}={v}" for k, v in r["verdicts"].most_common())
            print(f"{r['name']}\n    {inner}")

    print()
    print("차이는 파지 없이 성공 판정을 받은 에피소드 수다.")
    print("0 에 가까울수록 그 실행의 성공률을 그대로 신뢰할 수 있다.")
    print()
    print("계측없음 은 v1.3 이전 실행이다. grasp= 마커가 도입되기 전이므로")
    print("파지 실패가 아니라 판단할 수 없음을 뜻한다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
