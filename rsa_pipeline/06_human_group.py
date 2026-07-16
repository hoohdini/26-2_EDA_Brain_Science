"""
[6단계] 집단 인간 정확도 — 전체 참가자로 인간 곡선 안정화
--------------------------------------------------------
derivatives/Behavioral_data의 모든 sub-*.csv를 읽어 가림수준별
정확도를 참가자마다 구하고, 평균±표준오차(SEM)로 집계한다.
+ 밝기통제 모델 결과(probe_results_bright.csv)와 겹쳐 그림.

실행:  python 06_human_group.py   (행동 CSV들을 먼저 받아놨어야 함)
"""
import glob
import csv
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as _fm

import config as C

for _f in ["AppleGothic", "NanumGothic", "Malgun Gothic", "Noto Sans CJK KR"]:
    if any(_f in f.name for f in _fm.fontManager.ttflist):
        plt.rcParams["font.family"] = _f
        break
plt.rcParams["axes.unicode_minus"] = False


def per_subject_accuracy():
    files = sorted(glob.glob(str(C.BEHAVIORAL_DIR / "sub-*.csv")))
    if not files:
        raise FileNotFoundError(f"행동 CSV 없음: {C.BEHAVIORAL_DIR}\n"
                                "먼저 Behavioral_data 폴더를 다운로드하세요.")
    recs = []
    for f in files:
        rows = list(csv.DictReader(open(f)))
        if not rows:
            continue
        sub = rows[0].get("Sub", f.split("/")[-1])
        for o in (10, 70, 90):
            sel = [r for r in rows if r["occlusion_level"].replace("%", "") == str(o)]
            if not sel:
                continue
            acc = np.mean([1 if r["Keypress_Score"] == "1" else 0 for r in sel])
            try:
                rt = np.mean([float(r["reaction_time (ms)"]) for r in sel])
            except (KeyError, ValueError):
                rt = np.nan
            recs.append({"sub": sub, "occlusion": o, "accuracy": acc, "rt": rt})
    return pd.DataFrame(recs)


def main():
    print("=== 6단계: 집단 인간 정확도 ===")
    df = per_subject_accuracy()
    n = df["sub"].nunique()
    print(f"[정보] 참가자 {n}명")

    grp = df.groupby("occlusion")["accuracy"].agg(["mean", "sem"]).reset_index()
    rt = df.groupby("occlusion")["rt"].mean()
    print("\n[집단 인간 정확도 (평균 ± 표준오차)]")
    for _, r in grp.iterrows():
        print(f"  가림 {int(r['occlusion']):>2d}%: {r['mean']:.3f} ± {r['sem']:.3f}  "
              f"(반응시간 {rt[r['occlusion']]:.0f}ms)")
    df.to_csv(C.OUT_DIR / "human_per_subject.csv", index=False)
    grp.to_csv(C.OUT_DIR / "human_group.csv", index=False)

    make_plot(grp, n)
    print(f"\n=== 6단계 완료 ===\n저장: human_group.csv, human_per_subject.csv, "
          f"human_group_vs_model.png ({C.OUT_DIR})")


def make_plot(grp, n):
    occs = [10, 70, 90]
    means = [grp[grp.occlusion == o]["mean"].iloc[0] for o in occs]
    sems = [grp[grp.occlusion == o]["sem"].iloc[0] for o in occs]

    plt.figure(figsize=(7, 5))
    plt.errorbar(occs, means, yerr=sems, fmt="-o", color="black", lw=3, ms=9,
                 capsize=5, label=f"인간 집단 (n={n}, ±SEM)")

    bright_path = C.OUT_DIR / "probe_results_bright.csv"
    if bright_path.exists():
        br = pd.read_csv(bright_path)
        colors = {"ResNet50": "#E08040", "ViT": "#4F8A5B", "CORnet-S": "#2E5A88"}
        for m in ["ResNet50", "ViT", "CORnet-S"]:
            g = br[br.model == m].set_index("occlusion")["accuracy"]
            plt.plot(occs, [g.get(o, np.nan) for o in occs], "-o",
                     color=colors[m], lw=2, ms=6, label=f"{m} (밝기통제)")

    plt.axhline(0.5, ls=":", color="gray", label="우연(0.5)")
    plt.xticks(occs); plt.ylim(0.3, 1.02)
    plt.xlabel("가림 수준 (%)"); plt.ylabel("A/B 분류 정확도")
    plt.title(f"집단 인간(n={n}) vs 모델 — 가림에 따른 정확도")
    plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(C.OUT_DIR / "human_group_vs_model.png", dpi=140)
    plt.close()


if __name__ == "__main__":
    main()
