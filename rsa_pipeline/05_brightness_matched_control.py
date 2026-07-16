"""
[5단계] 밝기·색 통제 실험 — 출처(원본 vs 복원) 아티팩트 완전 제거 시도
--------------------------------------------------------------------
각 이미지를 (1) 흑백으로 바꾸고 (2) 물체(비검정) 영역의 밝기·대비를 공통값으로
정규화한다. 이러면 aircraft1(원본)이 더 밝던 출처 차이가 사라진다.
  - 이래도 정확도 유지 + 가림에 따라 저하 → 모델이 '형태'를 씀 (진짜)
  - 우연으로 붕괴 → 지금까지 A/B 성적은 대부분 '출처 아티팩트'였음
기존 컬러/흑백 결과는 보존, 별도 파일로 저장 + 3조건 비교표/그림.

실행:  python 05_brightness_matched_control.py
"""
import importlib.util
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C

_spec = importlib.util.spec_from_file_location("probe3", C.OUT_DIR.parent / "03_linear_probe.py")
p3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p3)

TARGET_MEAN = 110.0   # 물체 영역 목표 밝기
TARGET_STD = 45.0     # 물체 영역 목표 대비
BLACK_THR = 20        # 이 값 이하는 배경(검정)으로 간주


def normalize_object(pil):
    """흑백화 + 물체(비검정) 픽셀의 밝기·대비를 공통값으로 정규화."""
    from PIL import Image
    g = np.asarray(pil.convert("L")).astype(float)
    mask = g > BLACK_THR
    out = g.copy()
    if mask.sum() > 10:
        obj = g[mask]
        out[mask] = np.clip((obj - obj.mean()) / (obj.std() + 1e-6) * TARGET_STD + TARGET_MEAN, 0, 255)
    out[~mask] = 0.0  # 배경은 검정 유지
    return Image.fromarray(out.astype("uint8")).convert("RGB")


def load_norm_images(names):
    from PIL import Image
    from torchvision import transforms
    import torch
    base = transforms.Compose([
        transforms.Resize((p3.IMG_SIZE, p3.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return torch.stack([base(normalize_object(Image.open(C.stim_path(n)).convert("RGB")))
                        for n in names])


def main():
    print("=== 5단계: 밝기·색 통제 실험 ===")
    img_table = pd.read_csv(C.OUT_DIR / "image_table.csv")
    names = img_table["image"].tolist()
    occ = img_table["occlusion"].to_numpy()
    y = np.array([0 if "Aircraft1" in n else 1 for n in names])

    # 정규화 후 밝기 확인 (출처 차이가 사라졌는지)
    _check_brightness(names, y)

    images = load_norm_images(names)
    rows = []
    for mname in ("ResNet50", "ViT", "CORnet-S"):
        try:
            print(f"\n[모델] {mname} (밝기통제) 특징추출...")
            X = p3.extract_penult(mname, images)
        except Exception as e:
            print(f"  ⚠ {mname} 건너뜀: {e}")
            continue
        for r in p3.run_probe(X, y, occ):
            r["model"] = mname
            rows.append(r)
            print(f"   가림 {r['occlusion']:>2d}%: 정확도={r['accuracy']:.2f}")

    bright = pd.DataFrame(rows)[["model", "occlusion", "accuracy", "confidence", "entropy"]]
    bright.to_csv(C.OUT_DIR / "probe_results_bright.csv", index=False)
    _compare_table(bright)
    _compare_plot(bright)
    print("\n=== 5단계 완료 ===")
    print(f"저장: probe_results_bright.csv, probe_3conditions.png ({C.OUT_DIR})")


def _check_brightness(names, y):
    from PIL import Image
    b = {0: [], 1: []}
    for n, lab in zip(names, y):
        g = np.asarray(normalize_object(Image.open(C.stim_path(n)).convert("RGB")).convert("L")).astype(float)
        m = g > BLACK_THR
        if m.sum() > 10:
            b[lab].append(g[m].mean())
    print(f"[통제확인] 정규화 후 물체밝기  Aircraft1={np.mean(b[0]):.1f}±{np.std(b[0]):.1f}  "
          f"Aircraft2={np.mean(b[1]):.1f}±{np.std(b[1]):.1f}  (같아야 통제 성공)")


def _compare_table(bright):
    print("\n[3조건 비교] 정확도 (컬러 / 흑백 / 밝기통제)")
    try:
        col = pd.read_csv(C.OUT_DIR / "probe_results.csv")
        gray = pd.read_csv(C.OUT_DIR / "probe_results_gray.csv")
    except FileNotFoundError:
        print("  (컬러/흑백 결과 없음)"); return
    for m in ["ResNet50", "ViT", "CORnet-S"]:
        for o in [10, 70, 90]:
            def g(df):
                s = df[(df.model == m) & (df.occlusion == o)]["accuracy"]
                return float(s.iloc[0]) if len(s) else float("nan")
            print(f"  {m:9s} 가림{o:>2d}%:  {g(col):.2f} / {g(gray):.2f} / {g(bright):.2f}")


def _compare_plot(bright):
    occs = [10, 70, 90]
    colors = {"ResNet50": "#E08040", "ViT": "#4F8A5B", "CORnet-S": "#2E5A88"}
    # 인간
    try:
        import csv
        from collections import defaultdict
        h = defaultdict(lambda: [0, 0])
        for r in csv.DictReader(open(C.OUT_DIR.parent / "sub-01.csv")):
            o = int(r["occlusion_level"].replace("%", ""))
            h[o][0] += 1 if r["Keypress_Score"] == "1" else 0
            h[o][1] += 1
        H = {o: h[o][0] / h[o][1] for o in h}
    except Exception:
        H = None

    plt.figure(figsize=(7, 5))
    for m in ["ResNet50", "ViT", "CORnet-S"]:
        g = bright[bright.model == m].set_index("occlusion")["accuracy"]
        plt.plot(occs, [g.get(o, np.nan) for o in occs], "-o", color=colors[m], lw=2.2, ms=7, label=m)
    if H:
        plt.plot(occs, [H[o] for o in occs], "-o", color="black", lw=3, ms=9, label="인간")
    plt.axhline(0.5, ls=":", color="gray", label="우연(0.5)")
    plt.xticks(occs); plt.ylim(0.3, 1.02)
    plt.xlabel("가림 수준 (%)"); plt.ylabel("A/B 분류 정확도")
    plt.title("밝기·색 통제 후 — 인간 vs 모델")
    plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(C.OUT_DIR / "probe_3conditions.png", dpi=140)
    plt.close()


if __name__ == "__main__":
    main()
