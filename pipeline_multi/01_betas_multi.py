"""[1-multi] 안전 28명 각각 후두엽 beta 추출 → outputs_group/betas_sub-XX_run-N.npy
기존 01_fmri_to_betas.py 로직을 피험자 루프로 감쌈. Mac 로컬(nilearn 설치됨)에서 실행."""
import json, re, numpy as np, pandas as pd, nibabel as nib
from nilearn import datasets, image
from nilearn.maskers import NiftiMasker
from nilearn.glm.first_level import FirstLevelModel
import config_multi as C

def safe_name(f): return re.sub(r"[^0-9A-Za-z]","_",re.sub(r"\.jpg$","",f,flags=re.I))

def occ_mask(ref):
    ho=datasets.fetch_atlas_harvard_oxford("cort-maxprob-thr25-2mm")
    idx=[i for i,n in enumerate(ho.labels) if n in C.OCCIPITAL_LABELS]
    d=np.isin(np.asarray(ho.maps.dataobj),idx).astype("int8")
    m=nib.Nifti1Image(d,ho.maps.affine,ho.maps.header)
    return image.resample_to_img(m,ref,interpolation="nearest")

def image_table():
    fr=[]
    for s in C.SAFE_SUBJECTS:
        for run in C.RUNS:
            p=C.events_path(s,run)
            if not p.exists(): continue
            ev=pd.read_csv(p,sep="\t"); ev=ev[ev[C.COL_OCC].astype(str).isin(C.OCCLUSION_MAP)]
            for _,r in ev.iterrows():
                fr.append({"image":r[C.COL_IMG],"safe":safe_name(r[C.COL_IMG]),
                           "occlusion":C.OCCLUSION_MAP[str(r[C.COL_OCC])],
                           "aircraft":"A" if "Aircraft1" in str(r[C.COL_IMG]) else "B"})
    return pd.DataFrame(fr).drop_duplicates("image").sort_values("image").reset_index(drop=True)

def betas_for(s,run,masker,order):
    p=C.bold_path(s,run)
    if not p.exists(): print(f"  sub-{s} run-{run} BOLD 없음 → skip"); return None
    ev=pd.read_csv(C.events_path(s,run),sep="\t")
    ev=ev[ev[C.COL_OCC].astype(str).isin(C.OCCLUSION_MAP)].copy()
    ev["trial_type"]=ev[C.COL_IMG].apply(safe_name)
    ev["onset"]=pd.to_numeric(ev["onset"],errors="coerce")
    ev["duration"]=pd.to_numeric(ev["duration"],errors="coerce").fillna(4.0)
    ev=ev.dropna(subset=["onset"])
    m=FirstLevelModel(t_r=C.TR,hrf_model=C.HRF_MODEL,drift_model="cosine",high_pass=C.HIGH_PASS,
                      noise_model="ar1",smoothing_fwhm=None,standardize=False,minimize_memory=True,n_jobs=1)
    m.fit(run_imgs=str(p),events=ev[["onset","duration","trial_type"]])
    cols=set(m.design_matrices_[0].columns); nv=int(np.asarray(masker.mask_img_.dataobj).sum())
    B=np.full((len(order),nv),np.nan,np.float32)
    for i,sn in enumerate(order):
        if sn in cols: B[i]=masker.transform(m.compute_contrast(sn,output_type="effect_size")).ravel()
    return B

def main():
    tbl=image_table(); order=tbl["safe"].tolist()
    tbl.to_csv(C.OUT_DIR/"image_table.csv",index=False)
    print(f"공통 이미지 {len(order)}개, 안전 피험자 {len(C.SAFE_SUBJECTS)}명")
    ref=image.index_img(str(C.bold_path(C.SAFE_SUBJECTS[0],C.RUNS[0])),0)
    masker=NiftiMasker(mask_img=occ_mask(ref),standardize=False); masker.fit()
    for s in C.SAFE_SUBJECTS:
        for run in C.RUNS:
            B=betas_for(s,run,masker,order)
            if B is not None:
                np.save(C.OUT_DIR/f"betas_sub-{s}_run-{run}.npy",B)
                print(f"  saved betas_sub-{s}_run-{run}  ({(~np.isnan(B[:,0])).sum()}/{len(order)} img)")
    print("완료 → python 02_group_rsa.py")

if __name__=="__main__": main()
