# 가려진 객체 인식에서 인간과 인공지능의 비교 (26-2 EDA · Brain Science)

가림(occlusion) 수준이 인간과 비전 모델의 항공기 분류에 미치는 영향을, **행동(정확도)**과
**표상(RSA)** 두 축으로 비교하는 탐색적 분석. 데이터는 OpenNeuro **OIID(ds005226)** 를 사용.

## 핵심 결과

**1. 행동 — 인간이 극단 가림에서 더 강건 (`results/human_group_vs_model.png`)**

색·밝기 confound를 통제한 공정 비교에서, 가림이 심할수록 인간이 모델보다 우위:

| 가림 | 인간(n=65) | ResNet50 | ViT | CORnet-S |
|---|---|---|---|---|
| 10% | 0.96 | 0.98 | 1.00 | 1.00 |
| 70% | 0.79 | 0.66 | 0.44 | 0.86 |
| 90% | **0.62** | 0.60 | 0.46 | 0.54 |

- 깨끗할 땐(10%) 모델도 형태로 두 항공기를 잘 구분.
- **90%(극단 가림)에서 인간이 모든 모델보다 위** — 인간의 하향식 보완(amodal completion)이 극단 조건에서 발현.

**2. confound 통제 (`results/probe_color_vs_gray.png`)**

복원된 Aircraft2 이미지와 원본 Aircraft1 간 색 차이 때문에, 컬러로는 CORnet이 90%에서도 100%를
기록(허상). **흑백·밝기 통제** 후 모델들이 정상적으로 저하 → 색 아티팩트 확인 및 제거.

**3. 표상 — 모델은 가림으로, 뇌는 아니게 조직 (`results/rdm_compare.png`, `rsa_by_layer.png`)**

- 모델 RDM은 가림 수준으로 뚜렷한 3×3 블록 → 저수준 특징에 지배됨.
- 뇌 후두엽 RDM은 균일 → 가림으로 조직되지 않음.
- 뇌–모델 RSA는 약함(최고 0.056 / 노이즈 실링 0.18) — 단일 참가자 한계 + 위 불일치 반영.

## 파이프라인 (`rsa_pipeline/`)

| 스크립트 | 하는 일 |
|---|---|
| `00_check_data.py` | 데이터 경로·파일 점검 |
| `01_fmri_to_betas.py` | GLM → 후두엽 이미지별 beta 추출 |
| `02_build_rdms_rsa.py` | 뇌 RDM + 모델 RDM + RSA |
| `03_linear_probe.py` | 선형 프로브 A/B 분류(인간 실험 모사) |
| `04_grayscale_control.py` | 흑백 통제(색 confound 제거) |
| `05_brightness_matched_control.py` | 밝기·색 통제 |
| `06_human_group.py` | 전체 참가자 집단 인간 정확도 |

모델: **ResNet50**(피드포워드), **ViT**(전역 attention), **CORnet-S**(재귀). 얼린 사전학습
백본 + 선형 프로브(형태 인식)와 레이어 특징(RSA) 두 용도로 사용.

## 실행

```bash
cd rsa_pipeline
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install torch torchvision timm matplotlib
pip install git+https://github.com/dicarlolab/CORnet
# config.py의 DATA_ROOT(데이터 경로) 확인 후
python 00_check_data.py → 01 → 02 → 03 → 04 → 05 → 06
```

## 데이터 관련 주의

- OIID의 `stimuli` 폴더는 **Aircraft2 자리에 Aircraft1이 중복**된 알려진 문제가 있어, Aircraft2는
  복원본(`stimuli_aircraft2_v2`)을 사용.
- 인간 응답은 events가 아니라 `derivatives/Behavioral_data/sub-*.csv`에 있음.

## 한계

- 뇌 분석은 sub-01 단일 참가자(노이즈 실링 0.18) — 참가자 추가 필요.
- 후두엽 ROI에 고차 영역(LOC) 포함 → 초기 시각/LOC 분리 필요.
- Aircraft2가 복원본이라 색이 진짜 기체 차이인지 불확실 → 흑백·밝기 통제를 주 비교로 사용.

## 데이터 출처

Li, B. et al. (2023). *Brain Functional Representation of Highly Occluded Object Recognition.*
Brain Sciences, 13(10), 1387. 데이터: OpenNeuro ds005226 (CC0).
