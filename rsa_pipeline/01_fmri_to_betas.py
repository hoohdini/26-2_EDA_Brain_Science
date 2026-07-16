"""
[1단계] fMRI → 후두엽 ROI의 '이미지별 beta' 추출
------------------------------------------------
각 런의 전처리 BOLD에 GLM을 적합해, 이미지 하나하나를 조건으로 두고
그 이미지가 후두엽 복셀들을 얼마나 활성화했는지(beta)를 뽑는다.
결과: 런별 [이미지 × 후두엽복셀] 행렬 → 다음 단계(뇌 RDM)의 재료.

실행:  python 01_fmri_to_betas.py
필요:  pip install nilearn nibabel pandas numpy scikit-learn
"""
import json
import re
import numpy as np
import pandas as pd
import nibabel as nib
from nilearn import datasets, image
from nilearn.maskers import NiftiMasker
from nilearn.glm.first_level import FirstLevelModel

import config as C


# ------------------------------------------------------------
# 1. 후두엽 마스크 만들기 (Harvard-Oxford 아틀라스)
# ------------------------------------------------------------
def build_occipital_mask(reference_img):
    print("[마스크] Harvard-Oxford 아틀라스 로드 중...")
    ho = datasets.fetch_atlas_harvard_oxford("cort-maxprob-thr25-2mm")
    atlas_img, labels = ho.maps, ho.labels

    wanted_idx = [i for i, name in enumerate(labels) if name in C.OCCIPITAL_LABELS]
    found = [labels[i] for i in wanted_idx]
    print(f"[마스크] 선택된 후두엽 영역 {len(found)}개: {found}")
    if not wanted_idx:
        raise RuntimeError("후두엽 라벨을 찾지 못했습니다. config.OCCIPITAL_LABELS를 아틀라스 라벨과 대조하세요.")

    atlas_data = np.asarray(atlas_img.dataobj)
    mask_data = np.isin(atlas_data, wanted_idx).astype("int8")
    mask_img = nib.Nifti1Image(mask_data, atlas_img.affine, atlas_img.header)

    # BOLD 공간(res-2 MNI)에 맞춰 리샘플 (최근접 보간)
    mask_in_bold = image.resample_to_img(mask_img, reference_img, interpolation="nearest")
    n_vox = int(np.asarray(mask_in_bold.dataobj).sum())
    print(f"[마스크] 후두엽 복셀 수: {n_vox}")
    mask_in_bold.to_filename(str(C.OUT_DIR / "occipital_mask.nii.gz"))
    return mask_in_bold


# ------------------------------------------------------------
# 2. events → GLM용 조건표 (이미지 하나 = 조건 하나)
# ------------------------------------------------------------
def safe_name(fname: str) -> str:
    """이미지 파일명을 GLM 조건명으로 쓸 수 있게 정리."""
    base = re.sub(r"\.jpg$", "", fname, flags=re.IGNORECASE)
    return re.sub(r"[^0-9A-Za-z]", "_", base)


def load_stim_events(run: int) -> pd.DataFrame:
    ev = pd.read_csv(C.events_path(run), sep="\t")
    ev = ev[ev[C.COL_OCC].astype(str).isin(C.OCCLUSION_MAP.keys())].copy()
    ev["trial_type"] = ev[C.COL_IMG].apply(safe_name)
    ev["onset"] = pd.to_numeric(ev["onset"], errors="coerce")
    ev["duration"] = pd.to_numeric(ev["duration"], errors="coerce").fillna(4.0)
    ev = ev.dropna(subset=["onset"]).reset_index(drop=True)
    return ev


# ------------------------------------------------------------
# 3. 이미지 메타(가림/항공기) 표 만들기
# ------------------------------------------------------------
def build_image_table():
    frames = []
    for run in C.RUNS:
        ev = pd.read_csv(C.events_path(run), sep="\t")
        ev = ev[ev[C.COL_OCC].astype(str).isin(C.OCCLUSION_MAP.keys())]
        for _, r in ev.iterrows():
            # 항공기는 파일명에서 유도(Aircraft1=A, Aircraft2=B). 라벨 열은 n/a 때문에
            # float으로 읽혀 '0.0'이 되는 문제가 있어 파일명 기준이 더 안전.
            frames.append({
                "image": r[C.COL_IMG],
                "safe": safe_name(r[C.COL_IMG]),
                "occlusion": C.OCCLUSION_MAP[str(r[C.COL_OCC])],
                "aircraft": "A" if "Aircraft1" in str(r[C.COL_IMG]) else "B",
            })
    df = pd.DataFrame(frames).drop_duplicates(subset="image").sort_values("image").reset_index(drop=True)
    return df


# ------------------------------------------------------------
# 4. 런별 beta 추출
# ------------------------------------------------------------
def extract_betas_for_run(run, masker, image_order):
    print(f"\n[GLM] run-{run} 시작")
    bold = C.bold_path(run)
    if not bold.exists():
        raise FileNotFoundError(f"BOLD 파일 없음: {bold}")
    ev = load_stim_events(run)
    print(f"[GLM] run-{run} 자극 시행 {len(ev)}개, 고유 이미지 {ev['trial_type'].nunique()}개")

    model = FirstLevelModel(
        t_r=C.TR, hrf_model=C.HRF_MODEL, drift_model="cosine",
        high_pass=C.HIGH_PASS, noise_model="ar1",
        smoothing_fwhm=None, standardize=False,
        minimize_memory=True, n_jobs=1, verbose=0,
    )
    model.fit(run_imgs=str(bold), events=ev[["onset", "duration", "trial_type"]])
    design_cols = set(model.design_matrices_[0].columns)

    n_vox = int(np.asarray(masker.mask_img_.dataobj).sum())
    betas = np.full((len(image_order), n_vox), np.nan, dtype=np.float32)

    for i, safe in enumerate(image_order):
        if safe not in design_cols:
            continue  # 이 런에 없던 이미지
        emap = model.compute_contrast(safe, output_type="effect_size")
        betas[i, :] = masker.transform(emap).ravel()
        if (i + 1) % 30 == 0:
            print(f"   ...{i + 1}/{len(image_order)} 이미지 처리")

    n_ok = int((~np.isnan(betas[:, 0])).sum())
    print(f"[GLM] run-{run} 완료: {n_ok}/{len(image_order)} 이미지에 beta 생성")
    return betas


# ------------------------------------------------------------
# 5. 메인
# ------------------------------------------------------------
def main():
    print("=== 1단계: fMRI → 후두엽 이미지별 beta ===")

    # 참조 볼륨(첫 런 첫 볼륨)으로 마스크 공간 정렬
    ref = image.index_img(str(C.bold_path(C.RUNS[0])), 0)
    mask_img = build_occipital_mask(ref)
    masker = NiftiMasker(mask_img=mask_img, standardize=False)
    masker.fit()

    img_table = build_image_table()
    image_order = img_table["safe"].tolist()
    print(f"[정보] 공통 이미지 {len(image_order)}개 (가림 분포: "
          f"{img_table['occlusion'].value_counts().to_dict()})")
    img_table.to_csv(C.OUT_DIR / "image_table.csv", index=False)

    all_betas = {}
    for run in C.RUNS:
        betas = extract_betas_for_run(run, masker, image_order)
        np.save(C.OUT_DIR / f"betas_occipital_run-{run}.npy", betas)
        all_betas[run] = betas

    meta = {
        "subject": C.SUBJECT, "runs": C.RUNS,
        "n_images": len(image_order),
        "n_voxels": int(all_betas[C.RUNS[0]].shape[1]),
        "occipital_labels": C.OCCIPITAL_LABELS,
        "note": "행=이미지(image_table.csv 순서), 열=후두엽 복셀. NaN=해당 런에 없던 이미지.",
    }
    with open(C.OUT_DIR / "betas_meta.json", "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("\n=== 1단계 완료 ===")
    print(f"저장 위치: {C.OUT_DIR}")
    print("생성 파일: betas_occipital_run-1.npy, run-2.npy, image_table.csv, "
          "occipital_mask.nii.gz, betas_meta.json")


if __name__ == "__main__":
    main()
