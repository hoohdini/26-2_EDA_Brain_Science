"""템플릿 매칭 결정 규칙 강건성: 코사인 vs 유클리드 vs PCA-화이트닝(학습된 척도 근사).
셋 다 비슷하면 '붕괴는 척도 아티팩트가 아니라 표상 한계'로 확정."""
import importlib.util, numpy as np, pandas as pd, torch
from pathlib import Path
from PIL import Image
from torchvision import transforms
from sklearn.decomposition import PCA
import config as C
_s3=importlib.util.spec_from_file_location("p3",C.OUT_DIR.parent/"03_linear_probe.py"); p3=importlib.util.module_from_spec(_s3); _s3.loader.exec_module(p3)
_s5=importlib.util.spec_from_file_location("p5",C.OUT_DIR.parent/"05_brightness_matched_control.py"); p5=importlib.util.module_from_spec(_s5); _s5.loader.exec_module(p5)
STIM=Path("/root/eda/stimuli"); BREST=Path("/root/eda/stimuli_aircraft2_restored")
def sp(f): return (BREST if "Aircraft2" in f else STIM)/f
TEMPL=["/root/eda/aircraft1_original.png","/root/eda/aircraft2_original.png"]
t=pd.read_csv(C.OUT_DIR/"image_table.csv"); names=t["image"].tolist()
occ=t["occlusion"].to_numpy(); y=np.array([0 if "Aircraft1" in n else 1 for n in names])
NORM=transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
def mk(cond):
    if cond=="gray": pre=lambda im: transforms.Grayscale(3)(im)
    elif cond=="bright": pre=lambda im: p5.normalize_object(im)
    else: pre=lambda im: im
    base=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),NORM])
    return lambda im: base(pre(im.convert("RGB")))

def acc_by_level(pred):
    return {lv: float((pred[occ==lv]==y[occ==lv]).mean()) for lv in (10,70,90)}

rows=[]
for cond in ("gray","bright"):
    tf=mk(cond)
    test=torch.stack([tf(Image.open(sp(n))) for n in names]); templ=torch.stack([tf(Image.open(p)) for p in TEMPL])
    for m in ("ResNet50","ViT","CORnet-S"):
        Xt=p3.extract_penult(m,test); Xp=p3.extract_penult(m,templ)
        # 1) 코사인
        nrm=lambda A:A/(np.linalg.norm(A,axis=1,keepdims=True)+1e-9)
        pc=(nrm(Xt)@nrm(Xp).T).argmax(1)
        # 2) 유클리드 (가까운 템플릿)
        de=((Xt[:,None,:]-Xp[None,:,:])**2).sum(-1); pe=de.argmin(1)
        # 3) PCA-화이트닝(테스트셋 비지도 fit) 후 유클리드 = 마할라노비스 근사
        pca=PCA(n_components=min(50,len(names)-1),whiten=True,svd_solver='full').fit(Xt)
        Zt=pca.transform(Xt); Zp=pca.transform(Xp)
        dw=((Zt[:,None,:]-Zp[None,:,:])**2).sum(-1); pw=dw.argmin(1)
        for meth,pred in [("코사인",pc),("유클리드",pe),("PCA화이트닝",pw)]:
            a=acc_by_level(pred)
            rows.append({"cond":cond,"model":m,"metric":meth,**{f"acc{k}":v for k,v in a.items()}})
df=pd.DataFrame(rows); df.to_csv(C.OUT_DIR/"metric_robust.csv",index=False)
for cond in ("gray","bright"):
    print(f"\n===== {cond} : 척도별 정확도 (10/70/90) =====")
    for m in ("ResNet50","ViT","CORnet-S"):
        for meth in ("코사인","유클리드","PCA화이트닝"):
            r=df[(df.cond==cond)&(df.model==m)&(df.metric==meth)].iloc[0]
            print(f"  {m:9s} {meth:10s}: {r.acc10:.2f} / {r.acc70:.2f} / {r.acc90:.2f}")
