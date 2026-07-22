"""대칭 템플릿 매칭: A·B 모두 aircraft{1,2}_original의 2D회전+가림(같은 방법).
템플릿=두 원본. 인간 '2개 클린 타깃 암기 후 판별'에 대응. 클래스별 정확도 포함."""
import importlib.util, numpy as np, pandas as pd, torch
from pathlib import Path
from PIL import Image
from torchvision import transforms
import config as C
_s3=importlib.util.spec_from_file_location("p3",C.OUT_DIR.parent/"03_linear_probe.py"); p3=importlib.util.module_from_spec(_s3); _s3.loader.exec_module(p3)
_s5=importlib.util.spec_from_file_location("p5",C.OUT_DIR.parent/"05_brightness_matched_control.py"); p5=importlib.util.module_from_spec(_s5); _s5.loader.exec_module(p5)

STIM=Path("/root/eda/stimuli"); BREST=Path("/root/eda/stimuli_aircraft2_restored")
def sym_path(fname): return (BREST if "Aircraft2" in fname else STIM)/fname
TEMPL={0:"/root/eda/aircraft1_original.png",1:"/root/eda/aircraft2_original.png"}

t=pd.read_csv(C.OUT_DIR/"image_table.csv"); names=t["image"].tolist()
occ=t["occlusion"].to_numpy(); y=np.array([0 if "Aircraft1" in n else 1 for n in names])
NORM=transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
def mk(cond):
    if cond=="gray": pre=lambda im: transforms.Grayscale(3)(im)
    elif cond=="bright": pre=lambda im: p5.normalize_object(im)
    else: pre=lambda im: im
    base=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),NORM])
    return lambda im: base(pre(im.convert("RGB")))

rows=[]
for cond in ("color","gray","bright"):
    tf=mk(cond)
    test=torch.stack([tf(Image.open(sym_path(n))) for n in names])
    templ=torch.stack([tf(Image.open(TEMPL[k])) for k in (0,1)])
    for mname in ("ResNet50","ViT","CORnet-S"):
        Xt=p3.extract_penult(mname,test); Xp=p3.extract_penult(mname,templ)
        n=lambda A:A/(np.linalg.norm(A,axis=1,keepdims=True)+1e-9)
        pred=(n(Xt)@n(Xp).T).argmax(1)
        for lv in (10,70,90):
            m=occ==lv
            accA=(pred[m&(y==0)]==0).mean() if (m&(y==0)).sum() else np.nan
            accB=(pred[m&(y==1)]==1).mean() if (m&(y==1)).sum() else np.nan
            rows.append({"cond":cond,"model":mname,"occlusion":lv,
                         "accuracy":float((pred[m]==y[m]).mean()),
                         "accA":float(accA),"accB":float(accB)})
df=pd.DataFrame(rows); df.to_csv(C.OUT_DIR/"template_match_sym.csv",index=False)
print("[대칭 템플릿 매칭] 전체 정확도")
print(df.pivot_table(index=["cond","model"],columns="occlusion",values="accuracy").round(2).to_string())
print("\n클래스별 (accA / accB) — 밝기통제 조건")
for _,r in df[df.cond=="bright"].iterrows():
    print(f"  {r['model']:9s} 가림{int(r['occlusion']):>2d}%: A={r['accA']:.2f} B={r['accB']:.2f}")
