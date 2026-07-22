"""논문 인간 실험 모사: 두 clear 원본을 템플릿으로 암기 → 가려진 149장을 최근접(코사인) 판정.
컬러/흑백/밝기통제 3조건 × 3모델. 학습 없음(비지도), 인간의 '2 타깃 암기 후 판별'에 대응."""
import importlib.util, numpy as np, pandas as pd, torch
from PIL import Image
from torchvision import transforms
import config as C
_s3=importlib.util.spec_from_file_location("p3",C.OUT_DIR.parent/"03_linear_probe.py"); p3=importlib.util.module_from_spec(_s3); _s3.loader.exec_module(p3)
_s4=importlib.util.spec_from_file_location("p4",C.OUT_DIR.parent/"04_grayscale_control.py"); p4=importlib.util.module_from_spec(_s4); _s4.loader.exec_module(p4)
_s5=importlib.util.spec_from_file_location("p5",C.OUT_DIR.parent/"05_brightness_matched_control.py"); p5=importlib.util.module_from_spec(_s5); _s5.loader.exec_module(p5)

t=pd.read_csv(C.OUT_DIR/"image_table.csv"); names=t["image"].tolist()
occ=t["occlusion"].to_numpy(); y=np.array([0 if "Aircraft1" in n else 1 for n in names])
TEMPL=["/root/eda/aircraft1_original.png","/root/eda/aircraft2_original.png"]  # A, B

NORM=transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
def tf_color(pil): 
    return transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),NORM])(pil.convert("RGB"))
def tf_gray(pil):
    return transforms.Compose([transforms.Resize((224,224)),transforms.Grayscale(3),transforms.ToTensor(),NORM])(pil.convert("RGB"))
def tf_bright(pil):
    return transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),NORM])(p5.normalize_object(pil.convert("RGB")))

TF={"color":tf_color,"gray":tf_gray,"bright":tf_bright}

def feats(mname, tensor):
    return p3.extract_penult(mname, tensor)

rows=[]
for cond in ("color","gray","bright"):
    tf=TF[cond]
    test=torch.stack([tf(Image.open(C.stim_path(n))) for n in names])
    templ=torch.stack([tf(Image.open(p)) for p in TEMPL])
    for mname in ("ResNet50","ViT","CORnet-S"):
        Xt=feats(mname,test); Xp=feats(mname,templ)   # [149,d], [2,d]
        # 코사인 유사도
        Xtn=Xt/(np.linalg.norm(Xt,axis=1,keepdims=True)+1e-9)
        Xpn=Xp/(np.linalg.norm(Xp,axis=1,keepdims=True)+1e-9)
        sim=Xtn@Xpn.T                    # [149,2]
        pred=sim.argmax(1)               # 0=A,1=B
        for lv in (10,70,90):
            m=occ==lv
            rows.append({"cond":cond,"model":mname,"occlusion":lv,
                         "accuracy":float((pred[m]==y[m]).mean()),
                         "predA":float((pred[m]==0).mean())})
df=pd.DataFrame(rows); df.to_csv(C.OUT_DIR/"template_match_results.csv",index=False)
print(df.pivot_table(index=["cond","model"],columns="occlusion",values="accuracy").round(2).to_string())
print("\n예측A 비율(균형 점검):")
print(df.pivot_table(index=["cond","model"],columns="occlusion",values="predA").round(2).to_string())
