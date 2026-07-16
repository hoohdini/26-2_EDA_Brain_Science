# OIID RSA 파이프라인 (sub-01 파일럿)

후두엽 fMRI 표상과 비전 모델(ResNet·ViT·CORnet-S) 레이어 표상을 RSA로 비교합니다.

## 단계

| 스크립트 | 하는 일 | 상태 |
|---|---|---|
| `00_check_data.py` | 경로·파일 존재/크기 점검 | ✅ 제공 |
| `01_fmri_to_betas.py` | GLM → 후두엽 이미지별 beta 추출 | ✅ 제공 |
| `02_build_rdms_rsa.py` | 뇌 RDM + 모델 RDM + RSA + 그림 | ✅ 제공 |
| `03_linear_probe.py` | 선형 프로브 A/B 분류 정확도(인간 실험 모사) | ✅ 제공 |

## 실행 순서 (터미널)

```bash
cd rsa_pipeline

# 1) 가상환경 권장
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2) 경로 확인 — config.py의 DATA_ROOT가 본인 외장하드 경로와 같은지 확인
#    현재: /Volumes/Extreme SSD/ds005226-download

# 3) 데이터 점검 (빠름)
python 00_check_data.py

# 4) fMRI → beta (몇 분 소요, BOLD 로딩 때문)
python 01_fmri_to_betas.py

# 5) 2단계: 모델 라이브러리 설치 후 RSA
pip install torch torchvision timm matplotlib
pip install git+https://github.com/dicarlolab/CORnet   # CORnet-S
python 02_build_rdms_rsa.py
```

## 노트북 용량이 빠듯할 때 (torch·모델 캐시를 외장하드로)

모델 가중치는 첫 실행 시 자동 다운로드됩니다. 캐시를 외장하드로 돌리려면 실행 전:

```bash
export TORCH_HOME="/Volumes/Extreme SSD/torch_cache"
export HF_HOME="/Volumes/Extreme SSD/hf_cache"
```

(torch 패키지 자체 설치는 시스템 디스크에 ~2GB 필요. 부족하면 가상환경을 외장하드에 만드세요.)

## 결과물 (outputs/ 폴더)

- `betas_occipital_run-1.npy`, `run-2.npy` — [이미지 × 후두엽복셀] 행렬
- `image_table.csv` — 이미지 순서 + 가림수준 + 항공기(A/B)
- `occipital_mask.nii.gz` — 사용된 후두엽 마스크
- `betas_meta.json` — 메타정보

## 데이터 메모 (확인된 사실)

- sub-01: 2개 런, 각 150 자극시행(가림 10/70/90% 각 50), **고유 이미지 149개**(두 런이 동일 세트 → 반복측정으로 노이즈실링 가능).
- TR = 2초. 가림 코드 0.1 / 0.75 / 0.9 = 10 / 70 / 90%.
- events 열 주의: 이미지 파일명은 `stim_file` 열, 항공기 라벨(0=A,1=B)은 `stim_lable` 열 (json 설명이 뒤바뀜).

## 다음 단계 예고 (02)

`betas`로 **뇌 RDM(149×149)** 을 만들고, stimuli 이미지를 세 모델에 통과시켜 **레이어별 모델 RDM** 을 만든 뒤 **Spearman + 노이즈실링 + permutation** 으로 RSA 비교. 가림/항공기 성분 분리 분석 포함.
