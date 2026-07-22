"""
[3단계] 선형 프로브 — 인간 실험 환경 모사 (항공기 A/B 분류)
------------------------------------------------------------
인간 프로토콜: 깨끗한 타깃을 익힌 뒤, 가려진 이미지를 보고 A/B 판단.
모델 모사: 얼린 사전학습 백본 + 선형 분류기만 학습(백본은 안 건드림).
  - 학습: 10%(기준선) 이미지로만  → 인간이 '깨끗할 때 학습'한 것과 대응
  - 평가: 70% / 90% 이미지        → '가림 조건에서 시험'
  - 10% 자체 정확도는 10% 안에서 교차검증으로 추정
출력: 모델 × 가림수준별 정확도 + 확신도(softmax) + 엔트로피, 그림.

실행:  python 03_linear_probe.py
필요:  torch torchvision timm scikit-learn matplotlib  (+ CORnet-S)
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as _fm

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold

import config as C

# 한글 폰트
for _f in ["AppleGothic", "NanumGothic", "Malgun Gothic", "Noto Sans CJK KR"]:
    if any(_f in f.name for f in _fm.fontManager.ttflist):
        plt.rcParams["font.family"] = _f
        break
plt.rcParams["axes.unicode_minus"] = False

IMG_SIZE = 224
BATCH = 16
PCA_DIM = 30           # 학습 이미지가 ~49장이라 차원 축소로 과적합 방지
LOGREG_C = 0.5


# ============================================================
# 1. 이미지 로드
# ============================================================
def load_images(image_names):
    from PIL import Image
    from torchvision import transforms
    import torch
    tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return torch.stack([tf(Image.open(C.stim_path(n)).convert("RGB")) for n in image_names])


# ============================================================
# 2. 모델별 penultimate(마지막 특징) 추출
# ============================================================
def load_penult(mname):
    if mname == "ResNet50":
        from torchvision import models
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        return m, m.avgpool, "conv"
    if mname == "ViT":
        import timm
        m = timm.create_model("vit_base_patch16_224", pretrained=True)
        return m, m.blocks[-1], "cls"
    if mname == "CORnet-S":
        import cornet
        m = cornet.cornet_s(pretrained=True, map_location="cpu")
        m = m.module if hasattr(m, "module") else m
        return m, m.IT, "conv"
    raise ValueError(mname)


def extract_penult(mname, images):
    import torch
    model, layer, kind = load_penult(mname)
    store = {}
    h = layer.register_forward_hook(lambda mod, i, o: store.update(o=o.detach()))
    model.eval()
    feats = []
    with torch.no_grad():
        for s in range(0, images.shape[0], BATCH):
            model(images[s:s + BATCH])
            o = store["o"]
            if kind == "conv":         # [N,C,H,W] → 공간 평균
                v = o.mean(dim=(2, 3)) if o.dim() == 4 else o
            else:                       # ViT: CLS 토큰(index 0)
                v = o[:, 0, :]
            feats.append(v.cpu().numpy())
    h.remove()
    return np.concatenate(feats, axis=0)


# ============================================================
# 3. 프로브 학습/평가
# ============================================================
def run_probe(X, y, occ):
    """10%로 학습→70/90 평가, 10%는 교차검증. 반환: 결과 리스트."""
    def new_clf():
        return make_pipeline(
            StandardScaler(),
            PCA(n_components=min(PCA_DIM, (occ == 10).sum() - 1), svd_solver='full'),
            LogisticRegression(C=LOGREG_C, max_iter=3000),
        )

    train = occ == 10
    clf = new_clf().fit(X[train], y[train])
    out = []

    # 10%: 교차검증 예측
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    cv_pred = cross_val_predict(new_clf(), X[train], y[train], cv=cv, method="predict")
    cv_prob = cross_val_predict(new_clf(), X[train], y[train], cv=cv, method="predict_proba")
    out.append(_metrics(10, y[train], cv_pred, cv_prob))

    # 70 / 90: 10%로 학습한 분류기로 평가
    for lv in (70, 90):
        m = occ == lv
        pred = clf.predict(X[m])
        prob = clf.predict_proba(X[m])
        out.append(_metrics(lv, y[m], pred, prob))
    return out


def _metrics(occ_level, y_true, y_pred, proba):
    acc = float((y_pred == y_true).mean())
    conf = float(proba.max(axis=1).mean())                       # 평균 최대확률
    p = np.clip(proba, 1e-9, 1)
    ent = float((-(p * np.log(p)).sum(axis=1)).mean())            # 평균 엔트로피
    return {"occlusion": occ_level, "accuracy": acc, "confidence": conf, "entropy": ent}


# ============================================================
# 4. 메인
# ============================================================
def main():
    print("=== 3단계: 선형 프로브 (인간 실험 환경 모사) ===")
    img_table = pd.read_csv(C.OUT_DIR / "image_table.csv")
    names = img_table["image"].tolist()
    occ = img_table["occlusion"].to_numpy()
    # 항공기 라벨: 파일명에서 (Aircraft1=A=0, Aircraft2=B=1)
    y = np.array([0 if "Aircraft1" in n else 1 for n in names])
    print(f"[정보] 이미지 {len(names)}개, A={int((y==0).sum())} B={int((y==1).sum())}, "
          f"우연수준=0.50")

    images = load_images(names)
    rows = []
    for mname in ("ResNet50", "ViT", "CORnet-S"):
        try:
            print(f"\n[모델] {mname} 특징추출...")
            X = extract_penult(mname, images)
        except Exception as e:
            print(f"  ⚠ {mname} 건너뜀: {e}")
            continue
        for r in run_probe(X, y, occ):
            r["model"] = mname
            rows.append(r)
            print(f"   가림 {r['occlusion']:>2d}%: 정확도={r['accuracy']:.2f} "
                  f"확신도={r['confidence']:.2f} 엔트로피={r['entropy']:.2f}")

        # --- 진단: 항공기가 특징에서 디코딩 되나 (전체 149장, 5-fold CV) ---
        for scope, mask in [("전체", np.ones(len(y), bool)),
                            ("10%만", occ == 10)]:
            Xs, ys = X[mask], y[mask]
            # 5-fold CV라 학습 폴드는 약 0.8배 → PCA 차원을 그보다 작게
            n_pca = min(30, int(mask.sum() * 0.8) - 1)
            clf = make_pipeline(
                StandardScaler(),
                PCA(n_components=n_pca, svd_solver='full'),
                LogisticRegression(C=LOGREG_C, max_iter=3000))
            cv = StratifiedKFold(5, shuffle=True, random_state=0)
            pred = cross_val_predict(clf, Xs, ys, cv=cv)
            print(f"   [진단] 항공기 디코딩({scope}, n={mask.sum()}): "
                  f"정확도={(pred == ys).mean():.2f} (우연 0.50)")

    df = pd.DataFrame(rows)[["model", "occlusion", "accuracy", "confidence", "entropy"]]
    df.to_csv(C.OUT_DIR / "probe_results.csv", index=False)
    make_plots(df)
    print("\n=== 3단계 완료 ===")
    print(f"저장: probe_results.csv, probe_accuracy.png, probe_confidence.png ({C.OUT_DIR})")


def make_plots(df):
    for metric, fname, title, extra in [
        ("accuracy", "probe_accuracy.png", "모델 A/B 분류 정확도 (인간 실험 모사)", 0.5),
        ("confidence", "probe_confidence.png", "모델 확신도(평균 최대확률)", None),
    ]:
        plt.figure(figsize=(6.5, 4.6))
        for mname, g in df.groupby("model"):
            g = g.sort_values("occlusion")
            plt.plot(g["occlusion"], g[metric], "-o", lw=2.2, ms=7, label=mname)
        if extra is not None:
            plt.axhline(extra, ls="--", color="gray", label="우연 수준(0.5)")
        plt.xticks([10, 70, 90]); plt.xlabel("가림 수준 (%)"); plt.ylabel(metric)
        plt.title(title); plt.legend(); plt.grid(alpha=0.3)
        plt.tight_layout(); plt.savefig(C.OUT_DIR / fname, dpi=140); plt.close()


if __name__ == "__main__":
    main()
