"""
[4단계] 흑백(grayscale) 통제 실험 — CORnet 100%가 형태냐 색/출처냐 판별
------------------------------------------------------------------
색을 없앤(흑백) 이미지로 3단계와 동일한 프로브를 돌린다.
  - 흑백에서도 정확도 높음  → 모델이 '형태'를 씀 (진짜)
  - 흑백에서 정확도 급락    → 모델이 '색/출처 아티팩트'를 썼음 (confound)
기존 컬러 결과(probe_results.csv)는 건드리지 않고, 별도 파일로 저장 후 비교 그림 생성.

실행:  python 04_grayscale_control.py   (3단계를 먼저 돌려놨어야 함)
"""
import importlib.util
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C

# 3단계 함수 재사용 (파일명이 숫자로 시작해 일반 import 불가 → importlib)
_spec = importlib.util.spec_from_file_location("probe3", C.OUT_DIR.parent / "03_linear_probe.py")
p3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p3)


def load_gray_images(names):
    from PIL import Image
    from torchvision import transforms
    import torch
    tf = transforms.Compose([
        transforms.Resize((p3.IMG_SIZE, p3.IMG_SIZE)),
        transforms.Grayscale(num_output_channels=3),   # 색 제거(휘도만, 3채널로 복제)
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return torch.stack([tf(Image.open(C.stim_path(n)).convert("RGB")) for n in names])


def main():
    print("=== 4단계: 흑백 통제 실험 ===")
    img_table = pd.read_csv(C.OUT_DIR / "image_table.csv")
    names = img_table["image"].tolist()
    occ = img_table["occlusion"].to_numpy()
    y = np.array([0 if "Aircraft1" in n else 1 for n in names])
    print(f"[정보] 이미지 {len(names)}개 (흑백 변환), 우연=0.50")

    images = load_gray_images(names)
    rows = []
    for mname in ("ResNet50", "ViT", "CORnet-S"):
        try:
            print(f"\n[모델] {mname} (흑백) 특징추출...")
            X = p3.extract_penult(mname, images)
        except Exception as e:
            print(f"  ⚠ {mname} 건너뜀: {e}")
            continue
        for r in p3.run_probe(X, y, occ):
            r["model"] = mname
            rows.append(r)
            print(f"   가림 {r['occlusion']:>2d}%: 정확도={r['accuracy']:.2f} "
                  f"확신도={r['confidence']:.2f}")

    gray = pd.DataFrame(rows)[["model", "occlusion", "accuracy", "confidence", "entropy"]]
    gray.to_csv(C.OUT_DIR / "probe_results_gray.csv", index=False)
    compare_plot(gray)
    print("\n=== 4단계 완료 ===")
    print(f"저장: probe_results_gray.csv, probe_color_vs_gray.png ({C.OUT_DIR})")


def compare_plot(gray):
    color_path = C.OUT_DIR / "probe_results.csv"
    if not color_path.exists():
        print("  (컬러 결과 probe_results.csv 없음 → 비교 그림 생략)")
        return
    color = pd.read_csv(color_path)
    occs = [10, 70, 90]
    colors = {"ResNet50": "#E08040", "ViT": "#4F8A5B", "CORnet-S": "#2E5A88"}

    plt.figure(figsize=(7.5, 5))
    for mname in ["ResNet50", "ViT", "CORnet-S"]:
        c = color[color.model == mname].set_index("occlusion")["accuracy"]
        g = gray[gray.model == mname].set_index("occlusion")["accuracy"]
        if len(c):
            plt.plot(occs, [c.get(o, np.nan) for o in occs], "-o",
                     color=colors[mname], lw=2.2, ms=7, label=f"{mname} 컬러")
        if len(g):
            plt.plot(occs, [g.get(o, np.nan) for o in occs], "--s",
                     color=colors[mname], lw=2, ms=6, alpha=0.7, label=f"{mname} 흑백")
    plt.axhline(0.5, ls=":", color="gray", label="우연(0.5)")
    plt.xticks(occs); plt.ylim(0.3, 1.02)
    plt.xlabel("가림 수준 (%)"); plt.ylabel("A/B 분류 정확도")
    plt.title("컬러 vs 흑백 — 색/출처 confound 통제")
    plt.legend(fontsize=8, ncol=2); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(C.OUT_DIR / "probe_color_vs_gray.png", dpi=140)
    plt.close()


if __name__ == "__main__":
    main()
