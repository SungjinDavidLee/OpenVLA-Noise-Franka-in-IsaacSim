# Isaac Sim 안에서 생성한 시연으로 OpenVLA 파인튜닝하기

> 순천향대학교 시스템지능연구실

[English](README.md) | [한국어](README_ko.md)

`openvla/openvla-7b-finetuned-libero-spatial` 은 MuJoCo LIBERO-Spatial 에서
**84.4%**, Isaac Sim 6.0.1 에서 **8.6%** 를 낸다. 앞선 연구에서 그 격차의
상당 부분이 정책이 아니라 평가 하네스에 속한다는 것을 보였다. 종료 규칙만
바꿔 17.6% 로 올랐다.

남은 격차를 메우려면 Isaac 관측으로 다시 학습시켜야 하고, 그러려면 시연
데이터가 필요하다. 이 저장소는 그 데이터를 **Isaac Sim 안에서 모션 플래닝으로
생성**하려던 시도와 그것이 실패한 이유를 기록한다.

## 결과

스크립트 생성기로 1,000 에피소드를 만들어 796개가 성공 판정을 통과했고,
이를 학습에 썼다. 세 차례 파인튜닝을 수행했다.

| 실행 | task_success | 파지 동반 성공 | 첫 시도 정확도 |
|---|---:|---:|---:|
| 제로샷 v13 | 84 / 500 · 16.8% | 63 · 12.6% | 77% |
| 파인튜닝 591ep (replay + rollout) | 86 / 500 · 17.2% | 80 · 16.0% | 77% |
| **파인튜닝 796ep (스크립트)** | **37 / 500 · 7.4%** | **12 · 2.4%** | **70%** |

모든 지표가 나빠졌다. **모델의 한계가 아니다.** 같은 체크포인트와 같은 LoRA
설정으로 사람 유래 데이터는 파지 동반 성공 16.0%, 우리 데이터는 2.4% 를 낸다.
차이는 전적으로 데이터에 있다.

![단계별 통과](figures/a1_stage.png)

잡기까지는 정상인데 들어 올리기에서 무너진다. 185개가 파지에 성공했고 17개만
들어 올렸다. 원인은 학습 데이터에서 보인다.

![액션 분포](figures/a2_action.png)

z축 액션 중앙값이 **0 bin** 이다. 모델이 표현할 수 있는 최소 눈금보다 작다.
생성기가 축을 나눠 움직인 탓에 z 명령의 53% 가 정확히 0 이었고, 들어 올리기에
필요한 mm 단위 상승을 정책이 배운 적이 없다.

## 다섯 가지 원인

**모두 이번 실험의 데이터를 생성·변환하는 과정에서 발생했으며, 이전 저장소에
공개한 벤치마크 수치에는 영향이 없다.**

| # | 원인 | 발생 지점 | 상태 |
|---|---|---|---|
| 1 | 정지 프레임 27% | 생성기의 정지 구간 | **고침** |
| 2 | 액션 분포 양극단 | 생성기의 축 분리 이동 | 미해결 |
| 3 | 그리퍼 규약 0/1 | npz → RLDS 변환 | **고침** |
| 4 | 파지하지 않은 시연 28% | 파지 반경 설정과 선별 기준 | 미해결 |
| 5 | 언어 접지 손상 | 배치 고정 상태로 796회 반복 | 미해결 |

원인을 추적하는 과정에서 평가 도구의 한계 두 건도 드러났다. 이번 실패의
원인은 아니지만 이 시리즈의 모든 벤치마크 수치에 해당하므로 분석 문서
7장에서 따로 다룬다.

## 문서

| 파일 | 내용 |
|---|---|
| [`원인분석.md`](원인분석.md) | 전체 분석. 다섯 원인, 근거, 배제한 가설. **여기부터** |
| [`root_cause_analysis.md`](root_cause_analysis.md) | 위 문서의 영문판 |
| [`개선_방법론.md`](개선_방법론.md) | 개선 계획. 목표 지표, 생성기 재설계, 판단 분기 |

## 스크립트

각각의 역할과 실행 시점은 [`scripts/README.md`](scripts/README.md) 에 있다.

| 파일 | 용도 |
|---|---|
| `check_inference_path.py` | 추론 경로가 학습 조건을 재현하는지 확인. **학습 전에 실행** |
| `filter_noop.py` | 정지 프레임 제거 (1차) |
| `fix_gripper_convention.py` | 그리퍼 채널 0/1 → −1/+1 변환 (3차) |
| `select_grasped.py` | 실제 파지가 성립한 에피소드만 선별 (4차) |
| `recount_with_grasp.py` | 과거 벤치마크를 파지 기준으로 재집계. 재실행 불필요 |

## 이 시리즈에서 확인된 것

- 보고되는 sim-to-sim 격차의 상당 부분이 평가 하네스에 속할 수 있다.
  종료 규칙만으로 9.6% 가 17.6% 가 되었다.
- 병목은 지각이 아니라 접촉이다. 목표 선택·접근·자세 정렬은 95% 이상
  통과하지만 삽입과 접촉은 55.6% 다.
- 합성 시연은 원리적으로 가능하다. Qwen-VLA 는 IsaacLab 궤적 359,848개로
  사전학습한다. 다만 생성기의 설계가 그 데이터가 무언가를 가르치는지를
  결정한다. 우리 것은 그러지 못했다.
- 오프라인 지표는 폐루프 성공을 예측하지 못한다. L1 손실이 3분의 1로
  줄어드는 동안 성공률은 0이었다.

## 관련 저장소

| 단계 | 저장소 |
|---|---|
| MuJoCo 기준선 | [Libero-Spatial-MuJoCo-Baseline](https://github.com/bbiyak12e/Libero-Spatial-MuJoCo-Baseline) |
| Isaac Sim 이식 | [Libero-Spatial-IsaacSim](https://github.com/bbiyak12e/Libero-Spatial-IsaacSim) |
| S0–S10 실패 분석 | [Libero-Failure-Analysis-IsaacSim](https://github.com/bbiyak12e/Libero-Failure-Analysis-IsaacSim) |
| 하네스 튜닝 | [Libero-Harness-Tuning-IsaacSim](https://github.com/bbiyak12e/Libero-Harness-Tuning-IsaacSim) |
| 프롬프트 A/B | [Libero-Prompt-AB-IsaacSim](https://github.com/bbiyak12e/Libero-Prompt-AB-IsaacSim) |
| 평가 및 파인튜닝 | [Libero-Evaluation-and-Finetuning](https://github.com/bbiyak12e/Libero-Evaluation-and-Finetuning) |
| 파인튜닝 결과 | [Finetuned-Franka-OpenVLA-in-IsaacSim](https://github.com/bbiyak12e/Finetuned-Franka-OpenVLA-in-IsaacSim) |

## 참고 자료

- OpenVLA — [저장소](https://github.com/openvla/openvla) · [논문](https://arxiv.org/abs/2406.09246)
- LIBERO — [저장소](https://github.com/Lifelong-Robot-Learning/LIBERO)
- OpenVLA-OFT — [논문](https://arxiv.org/abs/2502.19645)
- VLAct — [저장소](https://github.com/starVLA/VLAct)
- Isaac Lab Mimic — [문서](https://isaac-sim.github.io/IsaacLab/main/source/overview/imitation-learning/teleop_imitation.html)

## 라이선스

MIT
