"""
[2단계] 뇌 RDM + 모델 RDM + RSA 비교
------------------------------------
1단계 beta로 뇌 RDM(149×149)을 만들고, 같은 자극을 세 비전 모델에 통과시켜
레이어별 모델 RDM을 만든 뒤 Spearman으로 비교한다.
+ 노이즈 실링, permutation 유의성, 가림/항공기 구조 분리 분석.

실행:  python 02_build_rdms_rsa.py
필요:  pip install torch torchvision timm matplotlib scipy
       pip install git+https://github.com/dicarlolab/CORnet   (CORnet-S)
"""
import json
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 한글 폰트 설정 (macOS는 AppleGothic 기본 제공). 깨짐 방지.
for _f in ["AppleGothic", "NanumGothic", "Malgun Gothic", "Noto Sans CJK KR"]:
    try:
        import matplotlib.font_manager as _fm
        if any(_f in f.name for f in _fm.fontManager.ttflist):
            plt.rcParams["font.family"] = _f
            break
    except Exception:
        pass
plt.rcParams["axes.unicode_minus"] = False

import config as C

# ============================================================
# 모델별 추출 레이어 (얕음 → 깊음)
# ============================================================
IMG_SIZE = 224
BATCH = 16
N_PERM = 1000

RESNET_LAYERS = ["layer1", "layer2", "layer3", "layer4", "avgpool"]
VIT_BLOCKS = [2, 5, 8, 11]
CORNET_AREAS = ["V1", "V2", "V4", "IT"]


# ============================================================
# 1. RDM / RSA 유틸
# ============================================================
def make_rdm(X):
    """X: [n_images, n_features] → 상삼각 condensed RDM (1 - 피어슨 상관)."""
    return pdist(X, metric="correlation")


def rsa(rdm_a, rdm_b):
    """두 condensed RDM의 Spearman 상관."""
    return spearmanr(rdm_a, rdm_b).correlation


def perm_test(rdm_brain, rdm_model, n=N_PERM, seed=0):
    """모델 RDM의 이미지 순서를 섞어 유의성 검정."""
    rng = np.random.default_rng(seed)
    obs = rsa(rdm_brain, rdm_model)
    sq = squareform(rdm_model)
    k = sq.shape[0]
    count = 0
    for _ in range(n):
        idx = rng.permutation(k)
        permd = squareform(sq[np.ix_(idx, idx)], checks=False)
        if rsa(rdm_brain, permd) >= obs:
            count += 1
    return obs, (count + 1) / (n + 1)


# ============================================================
# 2. 뇌 RDM (1단계 beta 로드)
# ============================================================
# 신뢰도 높은 복셀만 남길 때의 임계값(교차런 상관). None이면 전체 복셀 사용.
VOXEL_RELIABILITY_THR = 0.1


def voxel_reliability(b1, b2):
    """복셀별 run1-run2 상관(이미지에 걸쳐). 자극 신호가 재현되는 복셀 찾기."""
    a = b1 - b1.mean(0)
    b = b2 - b2.mean(0)
    num = (a * b).sum(0)
    den = np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0)) + 1e-12
    return num / den


def load_brain():
    img_table = pd.read_csv(C.OUT_DIR / "image_table.csv")
    b1 = np.load(C.OUT_DIR / "betas_occipital_run-1.npy")
    b2 = np.load(C.OUT_DIR / "betas_occipital_run-2.npy")

    # 두 런 모두 beta가 있는 이미지만 사용
    valid = ~(np.isnan(b1[:, 0]) | np.isnan(b2[:, 0]))
    b1, b2 = b1[valid], b2[valid]
    img_table = img_table[valid].reset_index(drop=True)

    # 항공기 라벨을 파일명에서 다시 유도(1단계 라벨 파싱 버그 우회)
    img_table["aircraft"] = np.where(
        img_table["image"].str.contains("Aircraft1"), "A", "B")

    print(f"[뇌] 사용 이미지 {len(img_table)}개, 후두엽 복셀 {b1.shape[1]}개")
    print(f"[뇌] 항공기 분포: {img_table['aircraft'].value_counts().to_dict()}, "
          f"가림 분포: {img_table['occlusion'].value_counts().to_dict()}")

    # --- 진단: 복셀 신뢰도 ---
    rel = voxel_reliability(b1, b2)
    print(f"[진단] 복셀 신뢰도(run1-run2) 평균={np.nanmean(rel):.3f}, "
          f"신뢰도>{VOXEL_RELIABILITY_THR} 복셀 {int((rel > VOXEL_RELIABILITY_THR).sum())}개 "
          f"/ {len(rel)}개")

    # --- 진단: 가림 수준별 후두엽 평균 반응 (신호가 있으면 단조 변화 기대) ---
    for lv in sorted(img_table["occlusion"].unique()):
        m = img_table["occlusion"].to_numpy() == lv
        print(f"[진단] 가림 {int(lv)}%: 후두엽 평균 beta = "
              f"{np.nanmean((b1[m] + b2[m]) / 2):.3f}")

    # --- 신뢰도 높은 복셀만 선택(선택적) ---
    if VOXEL_RELIABILITY_THR is not None:
        keep = rel > VOXEL_RELIABILITY_THR
        if keep.sum() >= 20:
            b1, b2 = b1[:, keep], b2[:, keep]
            print(f"[뇌] 신뢰 복셀 {int(keep.sum())}개로 RDM 계산")
        else:
            print("[뇌] ⚠ 신뢰 복셀이 너무 적어 전체 복셀 사용")

    brain_avg = (b1 + b2) / 2.0
    rdm_avg = make_rdm(brain_avg)
    rdm_r1, rdm_r2 = make_rdm(b1), make_rdm(b2)
    noise_ceiling = rsa(rdm_r1, rdm_r2)   # 런1 vs 런2 신뢰도
    print(f"[뇌] 노이즈 실링(run1 vs run2 RDM Spearman) = {noise_ceiling:.3f}")
    return img_table, rdm_avg, noise_ceiling


# ============================================================
# 3. 모델 특징 추출 (공통 훅)
# ============================================================
def load_images(img_table):
    from PIL import Image
    from torchvision import transforms
    tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    import torch
    tensors = []
    for fname in img_table["image"]:
        img = Image.open(C.stim_path(fname)).convert("RGB")  # Aircraft2는 복원폴더
        tensors.append(tf(img))
    return torch.stack(tensors)


def _pool(t):
    if t.dim() == 4:   # [N,C,H,W] conv
        return t.mean(dim=(2, 3))
    if t.dim() == 3:   # [N,T,D] 토큰
        return t.mean(dim=1)
    return t           # [N,D]


def extract(model, layer_modules, images):
    """layer_modules: {이름: nn.Module}. 반환: {이름: [N, feat] np.array}"""
    import torch
    acts = {name: [] for name in layer_modules}
    store = {}

    def hook(name):
        def fn(m, i, o):
            store[name] = o.detach()
        return fn

    handles = [mod.register_forward_hook(hook(name)) for name, mod in layer_modules.items()]
    model.eval()
    with torch.no_grad():
        for s in range(0, images.shape[0], BATCH):
            store.clear()
            _ = model(images[s:s + BATCH])
            for name in layer_modules:
                acts[name].append(_pool(store[name]).cpu().numpy())
    for h in handles:
        h.remove()
    return {name: np.concatenate(v, axis=0) for name, v in acts.items()}


def load_resnet():
    from torchvision import models
    m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    return m, {k: getattr(m, k) for k in RESNET_LAYERS}


def load_vit():
    import timm
    m = timm.create_model("vit_base_patch16_224", pretrained=True)
    return m, {f"block{i}": m.blocks[i] for i in VIT_BLOCKS}


def load_cornet():
    import cornet
    m = cornet.cornet_s(pretrained=True, map_location="cpu")
    m = m.module if hasattr(m, "module") else m
    return m, {a: getattr(m, a) for a in CORNET_AREAS}


MODEL_LOADERS = {"ResNet50": load_resnet, "ViT": load_vit, "CORnet-S": load_cornet}


# ============================================================
# 4. 구조(가림/항공기) RDM — 무엇이 표상을 지배하나
# ============================================================
def structure_rdms(img_table):
    occ = img_table["occlusion"].to_numpy(dtype=float)
    air = (img_table["aircraft"] == "A").to_numpy(dtype=float)
    occ_sq = np.abs(occ[:, None] - occ[None, :])          # 가림 차이(순서형)
    air_sq = (air[:, None] != air[None, :]).astype(float)  # 항공기 다름(이진)
    return squareform(occ_sq, checks=False), squareform(air_sq, checks=False)


# ============================================================
# 5. 메인
# ============================================================
def main():
    print("=== 2단계: 뇌 RDM + 모델 RDM + RSA ===")
    img_table, rdm_brain, noise_ceiling = load_brain()

    # 5-1. 가림/항공기 구조가 뇌 RDM을 얼마나 설명하나
    occ_rdm, air_rdm = structure_rdms(img_table)
    print(f"\n[구조] 뇌 RDM ~ 가림구조 : {rsa(rdm_brain, occ_rdm):.3f}")
    print(f"[구조] 뇌 RDM ~ 항공기구조: {rsa(rdm_brain, air_rdm):.3f}")

    # 5-2. 모델별·레이어별 RSA
    images = load_images(img_table)
    print(f"\n[모델] 자극 텐서 {tuple(images.shape)} 준비 완료")

    results = []
    best_rdms = {}   # mname -> (layer, condensed rdm, rsa)  최고 레이어 RDM 보관
    for mname, loader in MODEL_LOADERS.items():
        try:
            print(f"\n[모델] {mname} 로드/특징추출...")
            model, layers = loader()
            feats = extract(model, layers, images)
        except Exception as e:
            print(f"  ⚠ {mname} 건너뜀 (설치/로드 실패): {e}")
            continue
        for depth, (lname, X) in enumerate(feats.items()):
            rdm_m = make_rdm(X)
            r, p = perm_test(rdm_brain, rdm_m)
            results.append({"model": mname, "layer": lname, "depth": depth,
                            "rsa": r, "p": p})
            print(f"   {mname:9s} {lname:8s}  RSA={r:.3f}  p={p:.3f}")
            if mname not in best_rdms or r > best_rdms[mname][2]:
                best_rdms[mname] = (lname, rdm_m, r)

    res_df = pd.DataFrame(results)
    res_df.to_csv(C.OUT_DIR / "rsa_results.csv", index=False)

    # 최고 레이어 RDM 저장(.npy, 정사각형 형태)
    for mname, (lname, rdm_m, r) in best_rdms.items():
        np.save(C.OUT_DIR / f"rdm_model_{mname}.npy", squareform(rdm_m))

    # 5-3. 그림
    make_plots(res_df, rdm_brain, img_table, noise_ceiling, occ_rdm, air_rdm)
    plot_model_rdms(rdm_brain, best_rdms, img_table)  # 뇌 vs 모델 RDM 나란히

    print("\n=== 2단계 완료 ===")
    print(f"저장: rsa_results.csv, rdm_brain.png, rsa_by_layer.png, structure_bar.png, "
          f"rdm_compare.png, rdm_model_*.npy ({C.OUT_DIR})")


def plot_model_rdms(rdm_brain, best_rdms, img_table):
    """뇌 RDM과 각 모델 최고 레이어 RDM을 같은 순서로 나란히 히트맵."""
    if not best_rdms:
        return
    order = img_table.sort_values(["occlusion", "aircraft"]).index.to_numpy()
    occ_sorted = img_table["occlusion"].to_numpy()[order]
    bounds = np.searchsorted(np.sort(img_table["occlusion"].to_numpy()), [70, 90])

    panels = [("뇌 후두엽", rdm_brain)]
    for mname, (lname, rdm_m, r) in best_rdms.items():
        panels.append((f"{mname}\n{lname} (RSA={r:.3f})", rdm_m))

    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.4))
    if n == 1:
        axes = [axes]
    for ax, (title, rdm) in zip(axes, panels):
        sq = squareform(rdm)[np.ix_(order, order)]
        # 각 RDM을 0~1로 정규화해 무늬 비교가 쉽게
        sq = (sq - np.nanmin(sq)) / (np.nanmax(sq) - np.nanmin(sq) + 1e-12)
        im = ax.imshow(sq, cmap="viridis", vmin=0, vmax=1)
        ax.set_title(title, fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])
        for x in bounds:
            ax.axhline(x - 0.5, color="w", lw=0.6); ax.axvline(x - 0.5, color="w", lw=0.6)
    fig.suptitle("뇌 vs 모델 RDM (가림 10→70→90% 정렬, 흰선=가림 경계)", fontsize=13)
    fig.tight_layout()
    fig.savefig(C.OUT_DIR / "rdm_compare.png", dpi=140)
    plt.close(fig)


def make_plots(res_df, rdm_brain, img_table, nc, occ_rdm, air_rdm):
    # (a) 뇌 RDM 히트맵 (가림→항공기 순 정렬)
    order = img_table.sort_values(["occlusion", "aircraft"]).index.to_numpy()
    sq = squareform(rdm_brain)[np.ix_(order, order)]
    plt.figure(figsize=(6, 5))
    plt.imshow(sq, cmap="viridis")
    plt.colorbar(label="1 - 상관 (비유사도)")
    plt.title("뇌 후두엽 RDM (가림→항공기 정렬)")
    plt.tight_layout(); plt.savefig(C.OUT_DIR / "rdm_brain.png", dpi=140); plt.close()

    # (b) 레이어 깊이별 RSA (모델별 선) + 노이즈 실링
    if not res_df.empty:
        plt.figure(figsize=(7, 5))
        for mname, g in res_df.groupby("model"):
            g = g.sort_values("depth")
            plt.plot(g["depth"], g["rsa"], "-o", label=mname)
        plt.axhline(nc, ls="--", color="gray", label=f"노이즈 실링({nc:.2f})")
        plt.xlabel("레이어 깊이 (얕음→깊음)"); plt.ylabel("RSA (Spearman)")
        plt.title("후두엽 ↔ 모델 레이어 RSA")
        plt.legend(); plt.grid(alpha=0.3)
        plt.tight_layout(); plt.savefig(C.OUT_DIR / "rsa_by_layer.png", dpi=140); plt.close()

    # (c) 가림 vs 항공기 구조 기여
    plt.figure(figsize=(4.5, 4))
    plt.bar(["가림 구조", "항공기 구조"],
            [rsa(rdm_brain, occ_rdm), rsa(rdm_brain, air_rdm)],
            color=["#2E5A88", "#C0504D"])
    plt.ylabel("뇌 RDM과의 RSA"); plt.title("뇌 후두엽 표상을 지배하는 요인")
    plt.tight_layout(); plt.savefig(C.OUT_DIR / "structure_bar.png", dpi=140); plt.close()


if __name__ == "__main__":
    main()
