# 인간–AI 가림 인식 비교: 추가 실험 (2026-07)

기존 파이프라인(00–06: fMRI→beta→RDM/RSA + 선형 프로브)에 이어 수행한 분석·수정 모음.

## 1. 재현성 수정
- `rsa_pipeline/03_linear_probe.py`: PCA에 `svd_solver='full'` 지정. 기존엔 randomized SVD에
  시드가 없어 실행마다 정확도가 ±0.02 흔들렸음(예: CORnet 밝기70% 0.86↔0.84). 이제 결정적(참값 0.84).

## 2. ViT 전이 붕괴 규명·해결 — `rsa_pipeline/07_probe_transfer_fix.py`
- 현상: 10%로 학습한 선형 프로브를 70/90%에 적용 시 ViT만 우연 수준(0.44/0.46)으로 붕괴, 전부 한 클래스 예측.
- 원인: CLS 토큰이 '가림량' 축을 따라 크게 이동(covariate shift) → 10% 결정경계 전이 실패.
  정보 자체는 있음(수준 내부 5-fold CV는 90%에서도 1.00).
- 해결(비지도, 라벨 미사용): `center`(가림수준별 특징 평균 제거) 또는 `shiftproj`(가림량 부분공간만 직교 제거).
  ViT 회복(흑백 0.44/0.46→0.82/0.68), shiftproj는 ResNet 과보정도 방지.
- 결과: `results/vit_collapse_diagnostic.*`, `vit_fix_recovery.png`, `model_side_final*`.

## 3. 인간 프로토콜 충실 재현 — 템플릿 매칭
- 논문: 참가자는 각 항공기의 clear 원본을 1장씩(총 2장) 외운 뒤 가려진 이미지를 A/B 판별.
- `rsa_pipeline/template_match.py`: 두 원본을 프로토타입으로 코사인 최근접 판정(학습 없음).
- `rsa_pipeline/template_match_sym.py`: A·B를 같은 방식(2D회전+가림, 밝기 정합)으로 만든 대칭 세트.
  `generate_aircraft2_stimuli.py`가 aircraft2_original을 Aircraft1과 동일 방법으로 생성.
- 결과: 10%에선 작동(0.9±), 70/90%에서 우연으로 붕괴+한 클래스 쏠림. 인간(90%도 0.62 유지)과 뚜렷이 괴리.
  → 모델은 2개 템플릿만으로 인간식 가림 일반화(amodal completion)를 재현 못 함.
  `results/template_sym_vs_human.png`, `template_sym_classcollapse.png`.

## 4. 방법 강건성 — `rsa_pipeline/metric_robust.py`
- 코사인/유클리드/PCA-화이트닝 비교. 코사인=유클리드(결론 동일), 붕괴는 척도 아티팩트 아님.
  `results/metric_robust.csv`.

## 5. 다피험자 확장 — `pipeline_multi/`
- 검증된 안전 28명(sub-01~09,14~30,42,43)으로 그룹 뇌 RDM + 노이즈실링 + RSA.
- `01_betas_multi.py`(GLM), `02_group_rsa.py`(그룹 RSA), `06_human_group_safe.py`(인간 집단).
- `download_safe_subjects.sh`: OpenNeuro ds005226에서 안전 28명만 ETag 자체검증 후 다운로드.
- 인간 곡선(n=28): 10% 0.952 / 70% 0.783 / 90% 0.615 (n=13/65와 사실상 동일).

## 데이터 주의
- ds005226 v1.0.8은 일부 피험자 BOLD가 중복/손상 업로드됨 → 안전 28명만 사용.
- 자극: Aircraft1은 단일 뷰의 2D 회전, 재생성 Aircraft2(v2)는 3D 프레임 기반이라 자세 변이 종류가 다름.
  대칭 실험은 두 원본을 동일 2D회전 방식으로 통일해 이 비대칭을 제거.
