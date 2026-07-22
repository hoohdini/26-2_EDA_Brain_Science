"""[7] ViT 전이 붕괴 해결 프로브 (비지도 covariate-shift 보정)
--------------------------------------------------------------
문제: ViT는 10%로 학습한 선형 프로브를 70/90%에 적용 시 전부 한 클래스로 쏠려 우연 수준.
원인: CLS 토큰이 '가림량' 축을 따라 크게 이동(도메인 이동) → 10% 결정경계 전이 실패.
      (정보 자체는 있음: 각 가림수준 내부 5-fold CV는 90%에서도 1.00)
해결(둘 다 라벨 미사용):
  center    : 각 가림수준의 특징 평균을 제거 → ViT 회복 강함(90%도), 단 CNN 소폭 과보정 가능
  shiftproj : 가림수준 평균차가 만드는 '가림량 부분공간'만 직교 제거 → CNN 보존·ResNet 과보정 방지,
              ViT는 70% 강하게 회복(90%는 center가 더 강함)
출력: probe_results_fixed_{gray,bright}.csv (기존 03~05 결과는 보존)
실행: python 07_probe_transfer_fix.py"""
import importlib.util, numpy as np, pandas as pd
import config as C
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
_s3=importlib.util.spec_from_file_location("p3",C.OUT_DIR.parent/"03_linear_probe.py"); p3=importlib.util.module_from_spec(_s3); _s3.loader.exec_module(p3)
_s4=importlib.util.spec_from_file_location("p4",C.OUT_DIR.parent/"04_grayscale_control.py"); p4=importlib.util.module_from_spec(_s4); _s4.loader.exec_module(p4)
_s5=importlib.util.spec_from_file_location("p5",C.OUT_DIR.parent/"05_brightness_matched_control.py"); p5=importlib.util.module_from_spec(_s5); _s5.loader.exec_module(p5)

t=pd.read_csv(C.OUT_DIR/"image_table.csv"); names=t["image"].tolist()
occ=t["occlusion"].to_numpy(); y=np.array([0 if "Aircraft1" in n else 1 for n in names])

def adapt(X, method):
    if method=="none": return X
    if method=="center":
        Xt=X.copy()
        for lv in np.unique(occ):
            m=occ==lv; Xt[m]=X[m]-X[m].mean(0)
        return Xt
    if method=="shiftproj":
        m10=X[occ==10].mean(0)
        D=np.stack([X[occ==70].mean(0)-m10, X[occ==90].mean(0)-m10])
        Q,_=np.linalg.qr(D.T); return X-(X@Q)@Q.T
    raise ValueError(method)

def probe(X, method):
    Xt=adapt(X,method); tr=occ==10
    pipe=lambda: make_pipeline(StandardScaler(),PCA(n_components=min(30,tr.sum()-1), svd_solver='full'),
                               LogisticRegression(C=0.5,max_iter=3000))
    clf=pipe().fit(Xt[tr],y[tr]); out={}
    cv=StratifiedKFold(5,shuffle=True,random_state=0)
    out[10]=float((cross_val_predict(pipe(),Xt[tr],y[tr],cv=cv)==y[tr]).mean())
    for lv in (70,90): out[lv]=float((clf.predict(Xt[occ==lv])==y[occ==lv]).mean())
    return out

def main():
    for cond,loader in [("gray",p4.load_gray_images),("bright",p5.load_norm_images)]:
        images=loader(names); rows=[]
        for mname in ("ResNet50","ViT","CORnet-S"):
            X=p3.extract_penult(mname,images)
            for method in ("none","center","shiftproj"):
                r=probe(X,method)
                for lv in (10,70,90):
                    rows.append({"model":mname,"method":method,"occlusion":lv,"accuracy":r[lv]})
        df=pd.DataFrame(rows); df.to_csv(C.OUT_DIR/f"probe_results_fixed_{cond}.csv",index=False)
        print(f"\n[{cond}] 90% 정확도  (none→center→shiftproj)")
        for m in ("ResNet50","ViT","CORnet-S"):
            s=df[(df.model==m)&(df.occlusion==90)].set_index("method")["accuracy"]
            print(f"  {m:9s}: {s['none']:.2f} → {s['center']:.2f} → {s['shiftproj']:.2f}")
    print("\n저장: probe_results_fixed_gray.csv, probe_results_fixed_bright.csv")
if __name__=="__main__": main()
