# 실험 결과 (2026-11-23 ~ 11-28)

실험별 요약(`summary.md`)과 수치(`results.json` 등), 표와 그림만 모았습니다. 원시 출력과 trace, 벤치마크 데이터(`vispec_data/`)와 정책 체크포인트(`rl_ckpt/`)는 크기 때문에 저장소에 넣지 않았습니다(`.gitignore`).

공통 조건: LLaVA-v1.6-Vicuna-7B + ViSpec draft(`JLKang/ViSpec-llava-v1.6-vicuna-7b-hf`), RTX A6000, GPU당 배치 1, FP16, 문항은 데이터셋별 100개(벤치마크 스크립트와 같은 선택과 순서)입니다. 처리량은 문항별 tok/s의 평균이고, 이득은 따로 적지 않으면 ViSpec 기본 설정(깊이 3, 후보 30) 대비입니다.

| 날짜 | 폴더 | 질문 | 핵심 결과 | 코드 |
|---|---|---|---|---|
| 11-23 | [2026-11-23_motivation](2026-11-23_motivation/summary.md) | 깊이·후보 수를 동적으로 바꿀 여지가 있는가 | 데이터셋별 최적 고정값: 교차 검증 −0.4~+2.4%. 확신도 규칙(시뮬레이션): +2.4~+6.6%. 사이클별 oracle(미래를 아는 상한): +17.7~+26.0% | `motivation.sh`, `vispec/motivation/` |
| 11-23 | [draft_decay.json](2026-11-23_motivation/draft_decay.json) | draft가 자기 feature로 깊어질수록 나빠지는가 | top-1 적중률: COCO 0.80→0.60, ScienceQA 0.74→0.49, TextVQA 0.76→0.64, DocVQA 0.77→0.65 (6단계). 같은 토큰을 Target feature에서 새로 예측하면 0.74~0.86 유지 | `vispec/motivation/draft_decay.py` |
| 11-24 | [2026-11-24_ppo](2026-11-24_ppo/summary.md) | PPO 깊이·후보 수 정책 (처리량 보상, 처음부터 학습) | 기본 대비 −2.6%, 데이터셋별 튜닝 고정값 대비 −4.2% | `vispec/rl/train_ppo.py`, `vispec/rl/evaluate.py` |
| 11-25 | [2026-11-25_oracle_rl](2026-11-25_oracle_rl/summary.md) | oracle 비용 보상 PPO (확신도 규칙으로 초기화) | 확신도 규칙 대비 +0.23% [95% −0.40, +0.87], 기본 대비 +1.85% | `vispec/rl/oracle_*.py` |
| 11-25 | [2026-11-25_history_rl](2026-11-25_history_rl/summary.md) | 최근 검증 이력으로 임계값·후보 예산을 고르는 순차 PPO | 한 사이클 정책 대비 −0.23% [−0.83, +0.43] | `vispec/rl/history_*.py` |
| 11-27 | [2026-11-27_value_rl](2026-11-27_value_rl/summary.md) | 첫 draft 확장 점수를 보고 예산을 고르는 가치 정책 | 확신도 규칙 대비 +0.46% [−0.57, +1.72], 기본 대비 +2.03% | `vispec/rl/value_*.py` |
| 11-28 | [2026-11-28_checklist](2026-11-28_checklist/summary.md) | README "실험 시작 전 체크리스트" 0~3단계 | 0 pass (반복 편차 0.05~0.29%). 1 warn: 수락 길이는 논문의 ±1%, 배율은 prefill 포함이라 논문의 68~95%. 2 warn: RL 훅이 출력을 바꾼 문항 0개, 처리량 차이 0.3% 이내. 3 pass: draft가 사이클의 18~19% | `checklist.sh`, `checklist/` |

## 정리

- 깊이·후보 수를 RL로 조절하는 방식은 확신도 규칙을 넘지 못했습니다. 처음부터 학습한 PPO는 기본값보다 느렸고, 규칙으로 초기화한 세 가지는 규칙과 ±0.5% 안입니다.
- 체크리스트로 ViSpec 재현과 RL 훅의 무간섭을 확인했으므로, 위 결과는 기반 코드 문제가 아닙니다. draft가 사이클의 18~19%라 줄일 비용이 적은 것이 한계입니다.

## 측정 시 주의할 점

- 원본 ViSpec은 EOS를 확인하기 전에 받아들인 경로 전체를 붙입니다. 그래서 출력과 `new_tokens`에 EOS 뒤 토큰이 들어갑니다(100문항 중 COCO 44, ScienceQA 35, TextVQA 46문항). 출력을 비교할 때는 첫 EOS까지만 봐야 합니다.
- T=0에서도 드물게(관찰한 약 120개 프로세스 중 4개) 한 프로세스 전체가 동점에 가까운 토큰을 다르게 고릅니다. 처리량과 수락 길이에는 영향이 없습니다. 원인은 찾지 못했고, 입력·코드 경로·발열·옆 작업은 아닌 것으로 확인했습니다. 출력이 같은지 비교할 때는 프로세스 2~3개의 다수결을 쓰세요.
