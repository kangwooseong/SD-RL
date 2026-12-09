# 중간 풀이 채택 실험 코드 (`vispec/steprl`)

설계 문서: `docs/2026-12-06_step_accept_rl_design.md`

> **상태:** GPU에서 아직 실행해 보지 않은 코드입니다. 모델을 부르는 `models.py`, `policy.py`, `train.py`, `run.py`는 문법 검사만 했고, 나머지 로직(단계 분할, 실행 루프, 채점, 리포트)은 `tests/steprl`의 CPU 테스트를 통과했습니다. 반드시 게이트 0부터 순서대로 진행하세요.

기존 ViSpec 코드는 건드리지 않습니다. 모델은 `transformers`의 기본 클래스로 직접 올립니다(`requirements.txt`의 transformers 4.51.3 기준, 추가 의존성 없음).

## 구성

| 파일 | 내용 | GPU |
|---|---|---|
| `steps.py` | 프롬프트, 단계 유형 태깅, 답 추출 | - |
| `data.py` | ChartQA·ScienceQA 로더, 채점(relaxed accuracy, 선택지) | - |
| `models.py` | 모델 하나를 단계 단위로 생성시키는 래퍼. KV 캐시를 호출 사이에 유지 | 필요 |
| `runner.py` | 문항 하나의 실행 루프, 행동(수락/확인/재작성), 상태 특징 16개 | - |
| `deciders.py` | 비교군 규칙들과 학습된 정책 | - |
| `policy.py` | actor-critic MLP와 PPO 업데이트 | - |
| `train.py` | PPO 학습 | 필요 |
| `run.py` | 방법들을 문항 세트에 돌려 `records.jsonl` 기록 | 필요 |
| `report.py` | 게이트 판정, 표, 부트스트랩 구간 (`summary.md`, `results.json`) | - |
| `cost.py` | 호출 시간의 선형 비용 모델 (선택) | - |

## 실행 순서

```bash
./steprl.sh gate01   # 게이트 0, 1
./steprl.sh gate2    # 게이트 2, 5
./steprl.sh gate34   # 게이트 3, 4
./steprl.sh cost     # (선택) 보상용 비용 모델
./steprl.sh train    # PPO: λ 3개 × 시드 3개
./steprl.sh final    # 테스트 분할 최종 비교
```

모델, GPU, 문항 수는 환경변수로 바꿉니다. 예: `S=... L=... GPU=cuda:1 N_GATE=100 ./steprl.sh gate01`

각 단계의 원시 출력은 `vispec_data/steprl/`(git 제외)에 쌓입니다. 단계마다 생기는 `summary.md`와 `results.json`을 `results/날짜_이름/`으로 옮겨 커밋하세요. 중간에 끊긴 실행은 같은 명령을 다시 주면 이어서 돕니다.

### 게이트별 통과 기준 (`report.py`의 기본값, 모두 권장값)

| 게이트 | 보는 것 | 통과 |
|---|---|---|
| 0 | 캐시를 쓰는 단계별 생성(`accept_all`)이 한 번에 생성한 결과(`s_only`)와 같은가 | 답 일치 97% 이상 |
| 1 | S·L 단독 정답률과 시간 | 정답률 차 8%p 이상, L이 3배 이상 느림 |
| 2 | 고정 임계값 곡선의 양 끝 | S 단독·L 단독 정답률과 3%p 이내 |
| 3 | S의 치명적 오류가 어느 단계에 있는가 | 유형 쏠림 1.5배 이상 또는 앞쪽 1/3에 절반 이상 |
| 4 | 상태 특징이 그 오류를 예측하는가 | AUROC가 L 점수 단독보다 0.03 이상 높거나, 특징만으로 0.75 이상 |
| 5 | 문항 단위 oracle과 최선의 고정 임계값의 시간 차 | 15% 이상 |

게이트 0이 실패하면 `models.py`의 캐시 재사용에 문제가 있는 것이므로 이후 수치는 믿을 수 없습니다. 게이트 0의 `stepwise_overhead`(단계별 생성이 한 번에 생성하는 것보다 얼마나 느린지)도 함께 확인하세요. 이 값이 크면 모든 단계 단위 방법이 손해를 봅니다.

### 최종 비교

`final` 전에 검증 분할에서 고른 것을 환경변수로 넘깁니다.

```bash
POLICIES="policy:rl_ckpt/steprl/lam0.3_s0/policy_best.pt,policy:rl_ckpt/steprl/lam1.0_s2/policy_best.pt" \
EXTRA="type_rule:8:5,router:-0.3" REF=fixed:7 ./steprl.sh final
```

`type_rule`, `router`의 값과 λ별 체크포인트는 검증 분할(`--split val`)에서 먼저 골라야 합니다. `run.py`에 `--methods`로 후보들을 주고 `report.py`의 표에서 고르면 됩니다.

## 설계 문서와 다르게 한 부분

- **PPO:** `vispec/rl/ppo.py`의 `PPOTrainer`는 draft 컨트롤러의 두 네트워크에 묶여 있어, 같은 업데이트 식을 `policy.py`에 옮겨 적었습니다.
- **초기화:** 고정 임계값 정책은 "항상 확인"이므로, 행동 복제 대신 마지막 층을 확인 쪽으로 치우치게 초기화합니다(`--init-p-check 0.9`).
- **보상의 시간:** 기본은 실측 시간입니다. `./steprl.sh cost`로 비용 모델을 맞춘 뒤 `--cost-model`을 주면 예측 시간을 씁니다(R²가 0.8 미만이면 쓰지 마세요).
- **게이트 4 라벨:** 치명적 단계 이후의 단계는 잘못된 전제 위에 쓰인 것이라 양성·음성 어느 쪽에도 넣지 않고 제외했습니다.
- **학습에 쓰지 않는 벤치마크:** 로더는 ChartQA와 ScienceQA만 있습니다. 한쪽으로 학습하고 다른 쪽으로 평가하면 됩니다(`DATA=scienceqa ./steprl.sh final`). DocVQA 로더는 없습니다.
- **L 점수:** L에게 0~9 한 자리로 답하게 하고, 다음 토큰 분포에서 숫자의 기댓값을 점수로 씁니다. 프롬프트(`models.py`의 `SCORE_QUESTION`)와 척도는 SpecReason 논문 설정과 대조하지 않았습니다. 기준선을 논문과 맞추려면 이 부분을 확인해 고치세요.

## 알아 둘 점

- **대상 모델:** Qwen2.5-VL 계열(ChatML 형식)을 가정합니다. 다른 계열은 `models.py`의 점수 프롬프트 접미부를 고쳐야 하고, 시작할 때 오류로 알려 줍니다.
- **디코딩:** 모든 방법이 T=0, `repetition_penalty=1.0`입니다(Qwen 기본 설정의 반복 벌점은 끕니다).
- **이미지 해상도:** `--max-pixels`(기본 1280×28×28)로 이미지 토큰 수를 제한합니다. 차트의 작은 글씨가 안 읽히면 올리세요. 정답률과 시간이 함께 바뀝니다.
- **단계 유형 태깅:** `steps.py`의 규칙은 키워드 기반 휴리스틱입니다. 게이트 3 결과를 믿기 전에 실제 출력 수십 개를 눈으로 확인하세요.
- **시간:** 문항 시간은 이미지 전처리, 모든 모델 호출, 정책 계산을 포함한 실측입니다. L은 필요한 행동이 나오기 전까지 문항을 읽지 않습니다.
- **측정 조건:** 기존 체크리스트와 같이, 측정 중인 GPU에는 다른 작업을 올리지 마세요.
