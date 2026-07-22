"""[2-multi] 그룹 뇌 RDM + 노이즈실링 + 구조/모델 RSA
- 안전 28명 betas로 피험자별 RDM → 그룹 평균 RDM
- 노이즈실링: 상한(각 피험자 RDM ~ 그룹평균), 하한(LOO)
- 모델 RDM은 이미 만든 rdm_model_*.npy(자극 고정이라 피험자 무관)를 재사용
실행: python 02_group_rsa.py   (torch 불필요)"""
import numpy as np, pandas as pd
from pathlib import Path
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import config_multi as C

# 기존 단일피험자 결과 폴더(모델 RDM 재사용). 필요시 경로 수정.
ORIG_OUT = Path(__file__).resolve().parent.parent.parent / "rsa_pipeline" / "outputs"

def rdm(X): return pdist(X, metric="correlation")
def rsa(a,b): return spearmanr(a,b).correlation

def load_subject_rdms():
    tbl=pd.read_csv(C.OUT_DIR/"image_table.csv"); n=len(tbl)
    per_sub=[]; subs=[]
    for s in C.SAFE_SUBJECTS:
        f1=C.OUT_DIR/f"betas_sub-{s}_run-1.npy"; f2=C.OUT_DIR/f"betas_sub-{s}_run-2.npy"
        if not (f1.exists() and f2.exists()): continue
        b1,b2=np.load(f1),np.load(f2)
        valid=~(np.isnan(b1[:,0])|np.isnan(b2[:,0]))
        if valid.sum()<n*0.8:  # 이미지 손실 큰 피험자 제외
            print(f"  sub-{s}: 유효 이미지 {valid.sum()}/{n} → 제외"); continue
        avg=(b1+b2)/2.0
        # 결측 이미지는 전체 평균으로 대체(정렬 유지)
        avg=np.where(np.isnan(avg), np.nanmean(avg,axis=0), avg)
        per_sub.append(rdm(avg)); subs.append(s)
    print(f"[그룹] RDM 사용 피험자 {len(subs)}명: {subs}")
    return tbl, np.array(per_sub), subs

def noise_ceiling(per_sub):
    group=per_sub.mean(0)
    upper=np.mean([rsa(r,group) for r in per_sub])
    lows=[]
    for i in range(len(per_sub)):
        loo=np.delete(per_sub,i,axis=0).mean(0)
        lows.append(rsa(per_sub[i],loo))
    return group, upper, float(np.mean(lows))

def structure(tbl):
    occ=tbl["occlusion"].to_numpy(float); air=(tbl["aircraft"]=="A").to_numpy(float)
    return (squareform(np.abs(occ[:,None]-occ[None,:]),checks=False),
            squareform((air[:,None]!=air[None,:]).astype(float),checks=False))

def main():
    tbl, per_sub, subs = load_subject_rdms()
    group, nc_hi, nc_lo = noise_ceiling(per_sub)
    print(f"[노이즈실링] 상한={nc_hi:.3f}  하한(LOO)={nc_lo:.3f}   (단일 sub-01은 0.177였음)")
    occ_rdm, air_rdm = structure(tbl)
    print(f"[구조] 그룹RDM~가림={rsa(group,occ_rdm):.3f}  ~항공기={rsa(group,air_rdm):.3f}")

    rows=[{"target":"가림구조","rsa":rsa(group,occ_rdm)},
          {"target":"항공기구조","rsa":rsa(group,air_rdm)}]
    # 모델 RDM 재사용 (자극 순서 동일 가정: 둘 다 image 이름 오름차순 149개)
    for mname in ["ResNet50","ViT","CORnet-S"]:
        f=ORIG_OUT/f"rdm_model_{mname}.npy"
        if not f.exists(): print(f"  (모델 RDM 없음: {f})"); continue
        sq=np.load(f)                      # 정사각형
        if sq.shape[0]!=len(tbl):
            print(f"  ⚠ {mname} RDM 크기 {sq.shape[0]}≠이미지 {len(tbl)} → 순서 확인 필요, skip"); continue
        rm=squareform(sq,checks=False)
        r=rsa(group,rm); rows.append({"target":mname,"rsa":r})
        print(f"[모델] 그룹RDM ~ {mname}: RSA={r:.3f}  (상한 대비 {r/nc_hi:.0%})")
    pd.DataFrame(rows).to_csv(C.OUT_DIR/"group_rsa_results.csv",index=False)

    plt.figure(figsize=(7,5))
    labels=[r["target"] for r in rows]; vals=[r["rsa"] for r in rows]
    plt.bar(labels,vals,color=["#2E5A88","#C0504D"]+["#7BA05B"]*(len(labels)-2))
    plt.axhspan(nc_lo,nc_hi,color="gray",alpha=0.2,label=f"노이즈실링 {nc_lo:.2f}~{nc_hi:.2f}")
    plt.ylabel("그룹 뇌 RDM과의 RSA (Spearman)")
    plt.title(f"그룹(n={len(subs)}) 후두엽 RDM — 구조/모델 RSA"); plt.legend(); plt.grid(alpha=0.3)
    plt.xticks(rotation=15); plt.tight_layout()
    plt.savefig(C.OUT_DIR/"group_rsa.png",dpi=140); plt.close()
    print("저장: group_rsa_results.csv, group_rsa.png")

if __name__=="__main__": main()
