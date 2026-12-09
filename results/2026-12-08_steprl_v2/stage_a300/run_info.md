# 단계 A 300문항 실행 기록

MMMU와 MathVista 각 300문항의 공식 판정은 **fail**다. 두 모델을 같은 600문항에서 짝지었다. [판정표](a300_report_pooled/DECISION.md)

## 실행 환경

- 실행 디렉터리 `/ceph_data/jsh030809/SD-RL-steprl-ah/steprl_code`
- OUT `/ceph_data/jsh030809/SD-RL-steprl-ah/vispec_data/steprl/v2`
- MODEL_ARGS `--small /ceph_data/jsh030809/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/cc594898137f460bfe9f0759e9844b3ce807cfb5 --large /ceph_data/jsh030809/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-32B-Instruct/snapshots/7cfb30d71a1f4f49a57592323337a4a4727301da --device cuda:0 --large-device balanced --dtype bfloat16 --max-pixels 1003520 --seed 42 --max-step-tokens 96`
- Python `/ceph_data/jsh030809/SD-RL/.venv/bin/python`, PyTorch `2.7.0+cu128`, 정밀도 `bfloat16`
- 문항 선택 시드 42, 분할 `trainval`, 최대 이미지 픽셀 1,003,520, 단계 한도 32, 단계당 96토큰, 답변 한도 2,048토큰
- 탐욕 디코딩으로 GPU 작업자당 한 문항을 처리했다. 32B는 GPU 두 장에 분산했고 단독 생성의 전역 배치는 작업자당 1이다. GPU 쌍별 작업자는 서로 독립적이다.

## 측정 이력

| 시작일 (KST) | 서버 | 작업 | 물리 GPU | 작업자 소요 시간 |
|---|---|---|---|---:|
| 2026-12-08 | node61 | MMMU 32B 재측정·확장 | 1, 2 | 약 3시간 53분 32초 |
| 2026-12-08 | node61 | MathVista 32B 재측정·확장 | 3, 4 | 약 1시간 55분 27초 |
| 2026-12-09 | node60 | MathVista 7B 재측정을 포함한 마무리 작업 | 2,3 | 1286초 |

12월 8일 두 작업자는 23:48:53 KST에 시작했다. 각 과제 로그의 최종 수정 시각은 12월 9일 MMMU 03:42:25 KST, MathVista 01:44:20 KST였다. 전날 시간은 로그 기반 추정치다. 마무리 작업의 시간은 실행기가 기록한 경과 시간이다.

| 과제 | 모델 | 기존 1,024토큰에서 잘린 답 재측정 | 새로 확장한 문항 | 2,048토큰에도 잘린 답/300 |
|---|---|---:|---:|---:|
| mmmu | 7B | 0 | 0 | 0 (0.00%) |
| mmmu | 32B | 20 | 150 | 2 (0.67%) |
| mathvista | 7B | 3 | 0 | 3 (1.00%) |
| mathvista | 32B | 1 | 150 | 0 (0.00%) |

## 기존 측정에서 이어받은 내용

이 서버의 공유 저장소에는 32B의 2,048토큰 재측정과 두 과제의 300문항 확장이 이미 완료돼 있었다. 공식 마무리 스크립트는 기존 응답을 재사용하고, 이전 실행에서 1,024토큰에 도달했던 MathVista 7B 응답 3개를 재측정했다. MMMU 7B는 1,024토큰에 도달한 응답이 0개였다. 3B는 기존 기준선으로만 사용했다. 판정은 MMMU와 MathVista의 7B와 32B에 적용했다.

공식 실행 스크립트는 Git 커밋 `6d8f23a`의 `steprl_stageA_finish (1).sh`에서 가져왔다. 로컬 복사본의 Python 실행 진입점은 프로세스 이름을 `JSH`로 설정한다. [서버 코드 패치](local_changes.patch)의 기준 커밋은 `6d8f23a74f5f8c7c2ede0e9eff38b3e9c0f9a17c`다. [풀 통계](pool_stats.json)에는 공식 통계 명령의 출력과 분할 메타데이터가 있다.
