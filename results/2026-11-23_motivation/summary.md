# 동기 실험 요약 (plain ViSpec, RL 정책 없음)

- 결과 폴더: `vispec_data/motivation/main`
- 측정값(sweep)은 실제 wall-clock 수치이고, oracle·규칙 수치는 trace와 비용 모델로 만든 시뮬레이션입니다. 시뮬레이션 수치는 아래 "시뮬레이터 검증" 표가 받쳐 주는 범위에서만 인용하세요.
- 이득(%)은 모두 ViSpec 기본 설정 (깊이 3, 후보 30) 대비입니다.

## 1. 고정 설정 sweep (측정)

| 데이터셋 | 문항 | Target 단독 tok/s | 기본값 tok/s | 기본값 배율 | 최적 고정값 | 최적 이득 % [95% CI] | 교차 검증 이득 % | A/A 잡음 % |
|---|---|---|---|---|---|---|---|---|
| COCO caption | 100 | 34.2 | 84.0 | x2.46 | d5_n30 | +2.6 [+1.9, +3.2] | +2.4 | ±0.0 |
| ScienceQA | 100 | 26.8 | 52.9 | x1.97 | d3_n30 | +0.0 [+0.0, +0.0] | -0.4 | ±0.0 |
| TextVQA (OCR prompt) | 100 | 33.8 | 79.2 | x2.34 | d4_n30 | +2.0 [+1.0, +3.2] | +2.0 | ±0.0 |
| DocVQA | 100 | 31.5 | 70.6 | x2.24 | d4_n30 | +1.2 [+0.4, +2.1] | +0.1 | ±0.0 |

- 최적 이득 %: 같은 문항에서 고르고 잰 값(낙관적). 교차 검증 이득 %: 일부 문항에서 고른 설정을 나머지 문항에서 잰 값으로, "데이터셋별로 고정값을 튜닝하면 얻는 이득"의 정직한 추정치입니다.
- A/A 잡음: 같은 설정을 같은 문항에 한 번 더 돌렸을 때의 차이. 이보다 작은 설정 간 차이는 의미가 없습니다.
- COCO caption: 설정에 따라 출력이 달라진 문항 55/100개 (temperature 0에서는 반정밀도 오차로 드물게만 생겨야 합니다).
- ScienceQA: 설정에 따라 출력이 달라진 문항 23/100개 (temperature 0에서는 반정밀도 오차로 드물게만 생겨야 합니다).
- TextVQA (OCR prompt): 설정에 따라 출력이 달라진 문항 58/100개 (temperature 0에서는 반정밀도 오차로 드물게만 생겨야 합니다).
- DocVQA: 설정에 따라 출력이 달라진 문항 60/100개 (temperature 0에서는 반정밀도 오차로 드물게만 생겨야 합니다).

### 한 데이터셋에서 튜닝한 고정값을 다른 데이터셋에 쓰면 (측정, 이득 %)

| 튜닝한 곳 \ 적용한 곳 | COCO caption | ScienceQA | TextVQA (OCR prompt) | DocVQA |
|---|---|---|---|---|
| COCO caption (d5_n30) | +2.4 | -1.9 | +1.3 | +0.5 |
| ScienceQA (d3_n30) | +0.0 | -0.4 | +0.0 | +0.0 |
| TextVQA (OCR prompt) (d4_n30) | +2.6 | -1.0 | +2.0 | +1.2 |
| DocVQA (d4_n30) | +2.6 | -1.0 | +2.0 | +0.1 |

대각선은 교차 검증 이득입니다. 행마다 값이 크게 다르면 하나의 고정값으로는 부족하다는 뜻입니다.

- 모든 데이터셋에 공통으로 가장 좋은 고정값: `d4_n30` → COCO caption +2.6%, ScienceQA -1.0%, TextVQA (OCR prompt) +2.0%, DocVQA +1.2%
- 나머지 데이터셋에서 고른 고정값을 처음 보는 데이터셋에 적용: COCO caption `d4_n30` +2.6%, ScienceQA `d4_n30` -1.0%, TextVQA (OCR prompt) `d4_n30` +2.0%, DocVQA `d4_n30` +1.2%

### 사이클당 수락된 draft 토큰 (측정, 깊이별·후보 30)

| 데이터셋 | 깊이 | 0개 수락 사이클 % | 끝까지 수락 사이클 % | 평균 수락 토큰 |
|---|---|---|---|---|
| COCO caption | 1 | 1.4 | 94.9 | 1.94 |
| COCO caption | 2 | 1.7 | 81.9 | 2.74 |
| COCO caption | 3 | 2.1 | 62.5 | 3.32 |
| COCO caption | 4 | 2.4 | 40.1 | 3.65 |
| COCO caption | 5 | 2.4 | 22.4 | 3.82 |
| COCO caption | 6 | 2.4 | 11.7 | 3.93 |
| ScienceQA | 1 | 3.1 | 88.5 | 1.85 |
| ScienceQA | 2 | 3.0 | 65.4 | 2.48 |
| ScienceQA | 3 | 3.4 | 40.9 | 2.84 |
| ScienceQA | 4 | 4.6 | 21.3 | 2.97 |
| ScienceQA | 5 | 4.2 | 11.2 | 3.05 |
| ScienceQA | 6 | 4.4 | 4.8 | 3.06 |
| TextVQA (OCR prompt) | 1 | 3.0 | 89.6 | 1.87 |
| TextVQA (OCR prompt) | 2 | 3.7 | 69.6 | 2.52 |
| TextVQA (OCR prompt) | 3 | 4.2 | 47.2 | 2.93 |
| TextVQA (OCR prompt) | 4 | 4.3 | 29.3 | 3.17 |
| TextVQA (OCR prompt) | 5 | 4.9 | 17.8 | 3.28 |
| TextVQA (OCR prompt) | 6 | 4.7 | 10.8 | 3.37 |
| DocVQA | 1 | 4.5 | 85.5 | 1.81 |
| DocVQA | 2 | 5.2 | 64.6 | 2.42 |
| DocVQA | 3 | 5.9 | 42.9 | 2.78 |
| DocVQA | 4 | 6.2 | 26.3 | 2.98 |
| DocVQA | 5 | 6.5 | 15.7 | 3.08 |
| DocVQA | 6 | 6.7 | 9.9 | 3.14 |

0개 수락은 draft 트리가 통째로 버려진 사이클, 끝까지 수락은 트리가 더 깊었다면 더 받았을 수 있는 사이클입니다. 두 비율이 한 데이터셋 안에서 동시에 크면 고정 깊이 하나로는 양쪽을 다 잡을 수 없습니다.

## 2. 사이클 시간 분해 (profile)

| 데이터셋 | draft ms/사이클 | 검증 ms/사이클 | draft 비중 % | 토큰/사이클 | 첫 사이클 전 시간 비중 % | 비용 모델 R² (draft) | R² (검증) |
|---|---|---|---|---|---|---|---|
| COCO caption | 6.97 | 31.31 | 18.2 | 4.32 | 24.6 | 1.000 | 0.960 |
| ScienceQA | 6.93 | 29.40 | 19.1 | 3.80 | 39.9 | 1.000 | 0.942 |
| TextVQA (OCR prompt) | 6.98 | 31.82 | 18.0 | 3.95 | 16.6 | 1.000 | 0.963 |
| DocVQA | 7.09 | 32.17 | 18.1 | 3.79 | 16.5 | 1.000 | 0.963 |

첫 사이클 전 시간(이미지 인코딩 + 프롬프트 prefill + 첫 트리)은 어떤 예산 정책으로도 줄일 수 없는 부분입니다.

## 3. 시뮬레이터 검증 (trace + 비용 모델 vs 측정)

| 데이터셋 | 출력이 같은 실행 | 수락 길이 열 일치 % | 사이클 수 일치 % | 실행 시간 오차 % | 설정별 속도 오차 % | 기본값 대비 이득 오차 %p | 최적 설정 (시뮬 / 측정) |
|---|---|---|---|---|---|---|---|
| COCO caption | 2743/3600 | 85.1 | 95.8 | 1.1 | 1.1 | 1.03 | d4_n20 / d4_n30 |
| ScienceQA | 3268/3600 | 96.5 | 98.9 | 1.0 | 1.1 | 0.98 | d3_n30 / d3_n30 |
| TextVQA (OCR prompt) | 2572/3600 | 80.9 | 93.1 | 1.1 | 1.1 | 0.99 | d3_n20 / d4_n30 |
| DocVQA | 2648/3600 | 80.9 | 93.7 | 1.0 | 1.1 | 1.04 | d3_n20 / d5_n30 |

수락 길이 일치율은 100%에 가까워야 합니다(트리 재현이 맞다는 뜻). "기본값 대비 이득 오차"가 아래 표의 이득보다 충분히 작을 때만 시뮬레이션 이득을 믿을 수 있습니다.

## 4. 동적 예산의 여지 (시뮬레이션, 기본값 대비 %)

| 예산 선택 방식 | COCO caption | ScienceQA | TextVQA (OCR prompt) | DocVQA |
|---|---|---|---|---|
| best fixed budget (this dataset) | +3.4 | -0.2 | +2.4 | +2.1 |
| confidence-threshold depth rule | +5.1 | +2.4 | +6.6 | +6.2 |
| best fixed budget per prompt (oracle) | +4.8 | +2.6 | +4.4 | +4.3 |
| per-cycle oracle, size only (depth 3) | +10.1 | +8.1 | +11.4 | +11.9 |
| per-cycle oracle, depth only (size 30) | +13.2 | +9.6 | +14.4 | +13.9 |
| per-cycle oracle, depth and size | +23.0 | +17.7 | +25.9 | +26.0 |
| best fixed budget (extended space) | +3.4 | +0.0 | +2.4 | +2.1 |
| per-cycle oracle (extended space) | +24.6 | +18.6 | +27.8 | +27.8 |

- 고정 예산과 확신도 규칙은 고르지 않은 문항에서 채점한 값입니다. oracle은 정답을 미리 아는 상한이고, 실제 정책이 낼 수 있는 값이 아닙니다. 학습된 정책이 노릴 수 있는 구간은 "확신도 규칙"과 "사이클별 oracle" 사이입니다.
- 확신도 규칙이 이미 oracle에 가깝다면 RL의 추가 이득은 작고, 고정 예산과 oracle의 차이가 잡음 수준이면 동적 예산의 여지 자체가 작습니다.

| 데이터셋 | oracle 평균 깊이 | oracle 평균 후보 수 | 문항 간 깊이 표준편차 | 깊이 분산 중 문항 내부 비중 % | 첫 draft 토큰 top-1 적중 % | 전체 트리의 평균 일치 길이 | draft 확신도 AUROC |
|---|---|---|---|---|---|---|---|
| COCO caption | 3.49 | 19.6 | 0.33 | 95.7 | 79.9 | 5.12 | 0.880 |
| ScienceQA | 2.58 | 17.6 | 0.78 | 72.8 | 73.2 | 3.78 | 0.873 |
| TextVQA (OCR prompt) | 2.93 | 17.8 | 0.62 | 86.6 | 76.3 | 4.60 | 0.878 |
| DocVQA | 2.70 | 17.1 | 0.65 | 84.6 | 76.5 | 4.39 | 0.873 |

- 문항 내부 비중이 크면 사이클마다 조절해야 하고, 문항 간 표준편차가 크면 문항(이미지)에 따라 조절할 여지가 있습니다.
- draft 확신도 AUROC: 첫 draft 토큰의 top-1 확률로 그 토큰의 적중을 맞히는 정도(0.5 = 정보 없음). 정책 상태에 넣을 신호가 실제로 정보를 담고 있는지 보여 줍니다.

## 5. 이미지로 예측되는가 (데이터셋 내부 교차 검증 R²)

### 대상: 문항별 사이클당 평균 수락 토큰 (기본 설정)

| 특징 | COCO caption | ScienceQA | TextVQA (OCR prompt) | DocVQA |
|---|---|---|---|---|
| g_v + prompt shape | +0.069 (p=0.030) | -0.011 (p=0.622) | -0.016 (p=0.741) | +0.137 (p=0.005) |
| global visual feature g_v (16 principal components) | +0.081 (p=0.020) | -0.001 (p=0.249) | -0.011 (p=0.607) | +0.056 (p=0.010) |
| image statistics (entropy, edges, size, aspect) | -0.018 (p=0.821) | +0.034 (p=0.025) | -0.014 (p=0.711) | -0.012 (p=0.716) |
| prompt shape (text length, image tokens) | -0.016 (p=0.891) | -0.004 (p=0.582) | +0.002 (p=0.109) | +0.136 (p=0.005) |

### 대상: 문항별 oracle 평균 깊이

| 특징 | COCO caption | ScienceQA | TextVQA (OCR prompt) | DocVQA |
|---|---|---|---|---|
| g_v + prompt shape | +0.019 (p=0.070) | -0.023 (p=0.776) | -0.005 (p=0.423) | +0.115 (p=0.005) |
| global visual feature g_v (16 principal components) | +0.009 (p=0.100) | -0.016 (p=0.741) | -0.005 (p=0.448) | +0.019 (p=0.050) |
| image statistics (entropy, edges, size, aspect) | -0.022 (p=0.836) | -0.008 (p=0.652) | -0.025 (p=0.856) | -0.028 (p=0.910) |
| prompt shape (text length, image tokens) | -0.004 (p=0.652) | -0.002 (p=0.398) | -0.009 (p=0.741) | +0.153 (p=0.005) |

R²는 학습 폴드 평균으로 예측하는 것 대비이고(0 이하 = 정보 없음), p는 대상을 섞었을 때 이만큼 나올 확률입니다. 문항이 100개 안팎이라 작은 R²는 근거가 되지 못합니다. 데이터셋 간 차이는 프롬프트 종류·답변 길이와 섞여 있으므로 "시각 특징이 필요하다"는 근거는 이 표(데이터셋 내부)에서 찾아야 합니다.

## 그림

- `figures/sweep_heatmap.png`
- `figures/budget_curves.png`
- `figures/accept_distribution.png`
- `figures/time_breakdown.png`
- `figures/headroom_ladder.png`
- `figures/oracle_depth.png`
- `figures/oracle_depth_per_prompt.png`
- `figures/sim_heatmap.png`
- `figures/simulator_check.png`

표 원본은 `tables/`, 전체 수치는 `results.json`에 있습니다.
