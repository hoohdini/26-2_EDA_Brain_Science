#!/usr/bin/env python3
"""
Aircraft2 자극 150장 재생성 스크립트
====================================
기존 stimuli/의 Aircraft2 파일은 내용물이 Aircraft1 기체로 잘못 생성되어 있어,
aircraft2_original.png로부터 Aircraft2 자극을 새로 생성한다.

스펙 (기존 Aircraft1 자극 실측 분석 기반, 2026-07-10):
- 678x535 RGB JPEG, quality=75 (PIL q75 양자화 테이블 일치)
- 검정 배경, 이미지별 상이한 회전 각도 (0-180도 정수, 181개 중 150개 비복원 추출)
- Occlusion: 11x11px 순수 검정 정사각형을 항공기 픽셀(그레이스케일>40) 위에
  랜덤 배치, 가려진 항공기 픽셀 비율이 목표 p(10/70/90%)에 도달할 때까지 반복
- 출력: stimuli_aircraft2_restored/Aircraft2_{level}%_{i}.jpg (기존 파일 미수정)

한계: 원본 SynISAR의 시점별 프레임(회전각마다 산란 특성이 다른 실제 ISAR 영상)이
없으므로, 단일 뷰 이미지의 2D 평면 회전으로 근사한다.
"""

import csv
import os
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------- 상수
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ORIGINAL_PATH = os.path.join(BASE_DIR, "aircraft2_original.png")
STIMULI_DIR = os.path.join(BASE_DIR, "stimuli")
OUT_DIR = os.path.join(BASE_DIR, "stimuli_aircraft2_restored")

CANVAS_W, CANVAS_H = 678, 535
JPEG_QUALITY = 75
BRIGHT_THRESHOLD = 40          # 항공기 픽셀 판정 (그레이스케일 >40)
SQUARE = 11                    # occlusion 정사각형 한 변 (px)
HALF = SQUARE // 2
LEVELS = [10, 70, 90]          # occlusion %
N_PER_LEVEL = 50
TOL = 0.005                    # 목표 대비 허용 오차 ±0.5%p
GLOBAL_SEED = 20260710

# Aircraft1 실측 기준값 (비교 표용): 레벨 -> (평균, 표준편차)
A1_REFERENCE = {10: (33600, 600), 70: (11100, 900), 90: (3700, 400)}


# ---------------------------------------------------------------- 생성 단계
def load_base_image() -> Image.Image:
    """원본 RGBA를 검은 배경에 합성, 배경색 제거 후 678x535 캔버스로 스케일링.

    aircraft2_original의 배경은 순수 검정이 아니라 어두운 적색
    (중앙값 RGB [15,7,7], gray 최대 16)이어서, Aircraft1 자극의
    검정 배경 특성(<10 픽셀 비율 ~89%, 평균 밝기 ~14)과 맞추기 위해
    per-channel 배경 중앙값을 전체에서 차감한다 (배경 노이즈 폭이 작아
    항공기 픽셀 손상 없음). 차감 후 밝은 픽셀(>40)이 목표 하한(33,000px)에
    약간 못 미치므로, 중앙 배치 업스케일로 면적을 범위 내로 보정한다.
    """
    rgba = Image.open(ORIGINAL_PATH).convert("RGBA")
    black = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
    arr = np.array(Image.alpha_composite(black, rgba).convert("RGB")).astype(int)

    # 배경(이미지의 ~90%)이 지배적이므로 전체 중앙값 = 배경색
    bg_median = np.median(arr.reshape(-1, 3), axis=0)
    cleaned = Image.fromarray(np.clip(arr - bg_median, 0, 255).astype(np.uint8))

    scale = 1.0
    while scale <= 1.10:
        w, h = round(CANVAS_W * scale), round(CANVAS_H * scale)
        resized = cleaned.resize((w, h), Image.BICUBIC)
        base = Image.new("RGB", (CANVAS_W, CANVAS_H), (0, 0, 0))
        base.paste(resized, ((CANVAS_W - w) // 2, (CANVAS_H - h) // 2))
        n_bright = int((np.array(base.convert("L")) > BRIGHT_THRESHOLD).sum())
        if n_bright >= 33000:
            break
        scale = round(scale + 0.005, 3)

    assert 33000 <= n_bright <= 38000, f"항공기 면적 {n_bright}px가 목표 범위 밖"
    print(f"  배경 중앙값 {bg_median.astype(int).tolist()} 차감, "
          f"스케일 {scale} -> 항공기 밝은 픽셀 {n_bright}px")
    return base


def assign_rotations(rng: np.random.Generator) -> Dict[int, np.ndarray]:
    """0-180도 정수 181개 중 150개 비복원 추출, 레벨당 50개 배정."""
    angles = rng.choice(np.arange(181), size=150, replace=False)
    return {
        level: angles[k * N_PER_LEVEL:(k + 1) * N_PER_LEVEL]
        for k, level in enumerate(LEVELS)
    }


def occlude(img_arr: np.ndarray, aircraft: np.ndarray, target: float,
            rng: np.random.Generator) -> Tuple[np.ndarray, float]:
    """11x11 검정 정사각형을 항공기 픽셀 위에 하나씩 찍어 목표 비율까지 가림.

    매 단계 (가려진 항공기 픽셀 / 원래 항공기 픽셀)을 갱신하며,
    목표 도달 시 중단. 마지막 정사각형이 목표+0.5%p를 넘기게 될 경우
    후보 지점을 다시 뽑아 초과가 허용치 내인 지점을 사용한다.
    """
    n_total = int(aircraft.sum())
    occluded = np.zeros_like(aircraft)
    n_occ = 0

    def square_bounds(cy, cx):
        return (max(cy - HALF, 0), min(cy + HALF + 1, CANVAS_H),
                max(cx - HALF, 0), min(cx + HALF + 1, CANVAS_W))

    while n_occ / n_total < target:
        # 아직 가려지지 않은 항공기 픽셀에서 중심 후보 추출
        ys, xs = np.where(aircraft & ~occluded)
        if len(ys) == 0:
            break
        placed = False
        for _ in range(500):  # 초과 방지용 후보 재추출 (실제로는 1회로 거의 충분)
            k = rng.integers(len(ys))
            y0, y1, x0, x1 = square_bounds(int(ys[k]), int(xs[k]))
            gain = int((aircraft[y0:y1, x0:x1] & ~occluded[y0:y1, x0:x1]).sum())
            if (n_occ + gain) / n_total <= target + TOL:
                img_arr[y0:y1, x0:x1] = 0
                occluded[y0:y1, x0:x1] = True
                n_occ += gain
                placed = True
                break
        if not placed:  # 어떤 후보든 초과 -> 가장 근접한 마지막 후보 강제 사용
            img_arr[y0:y1, x0:x1] = 0
            occluded[y0:y1, x0:x1] = True
            n_occ += gain
            break

    return img_arr, n_occ / n_total


def generate() -> List[dict]:
    """150장 생성. 각 이미지의 메타(파일명, 레벨, 각도, 실제 가림 비율 등) 반환."""
    os.makedirs(OUT_DIR, exist_ok=True)
    base = load_base_image()
    master_rng = np.random.default_rng(GLOBAL_SEED)
    rotations = assign_rotations(master_rng)

    records = []
    for level in LEVELS:
        target = level / 100.0
        for i in range(1, N_PER_LEVEL + 1):
            angle = int(rotations[level][i - 1])
            # 이미지별 시드 파생 (전역 시드 고정 -> 재현 가능)
            img_rng = np.random.default_rng(GLOBAL_SEED + level * 1000 + i)

            rotated = base.rotate(angle, resample=Image.BICUBIC,
                                  expand=False, fillcolor=(0, 0, 0))
            arr = np.array(rotated)
            aircraft = np.array(rotated.convert("L")) > BRIGHT_THRESHOLD
            n_full = int(aircraft.sum())

            arr, achieved = occlude(arr, aircraft, target, img_rng)

            fname = f"Aircraft2_{level}%_{i}.jpg"
            Image.fromarray(arr).save(os.path.join(OUT_DIR, fname),
                                      quality=JPEG_QUALITY)
            records.append({
                "filename": fname, "level": level, "angle": angle,
                "n_aircraft_full": n_full, "achieved_occlusion": achieved,
            })
        print(f"  {level}% 레벨 {N_PER_LEVEL}장 생성 완료")
    return records


# ---------------------------------------------------------------- 검증 단계
def measure_bright(path: str) -> Tuple[int, float, float]:
    """저장된 JPEG의 밝은 픽셀 수, 평균 밝기, 픽셀<10 비율."""
    g = np.array(Image.open(path).convert("L"))
    return int((g > BRIGHT_THRESHOLD).sum()), float(g.mean()), float((g < 10).mean())


def validate(records: List[dict]) -> List[dict]:
    """저장된 JPEG 재측정 -> 목표 (1-p) 대비 오차를 CSV로 저장."""
    rows = []
    for r in records:
        path = os.path.join(OUT_DIR, r["filename"])
        n_bright, mean_l, dark = measure_bright(path)
        remaining = n_bright / r["n_aircraft_full"]
        target_remaining = 1 - r["level"] / 100.0
        rows.append({
            "filename": r["filename"], "level": r["level"],
            "rotation_deg": r["angle"],
            "n_aircraft_full": r["n_aircraft_full"],
            "n_bright_remaining": n_bright,
            "remaining_ratio": round(remaining, 4),
            "target_ratio": target_remaining,
            "error_pp": round((remaining - target_remaining) * 100, 3),
            "mean_luminance": round(mean_l, 2),
            "dark_pixel_ratio": round(dark, 4),
        })

    csv_path = os.path.join(BASE_DIR, "validation_report.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n검증 CSV 저장: {csv_path}")

    errors = np.array([abs(r["error_pp"]) for r in rows])
    ok = (errors <= 1.0).all()
    print(f"잔존 비율 오차: 최대 {errors.max():.3f}%p, 평균 {errors.mean():.3f}%p "
          f"-> 전 이미지 ±1%p 이내: {'통과' if ok else '실패'}")
    return rows


def compare_with_aircraft1(rows: List[dict]):
    """기존 Aircraft1 자극과 통계 비교 표 출력."""
    print("\n=== Aircraft1(기존) vs Aircraft2(신규) 통계 비교 ===")
    header = (f"{'레벨':>4} | {'구분':<10} | {'크기':>9} | {'평균밝기':>8} | "
              f"{'<10비율':>7} | {'밝은픽셀 평균±SD':>18}")
    print(header)
    print("-" * len(header))

    for level in LEVELS:
        # Aircraft1 실측
        a1_bright, a1_mean, a1_dark, a1_size = [], [], [], None
        for i in range(1, N_PER_LEVEL + 1):
            p = os.path.join(STIMULI_DIR, f"Aircraft1_{level}%_{i}.jpg")
            if not os.path.exists(p):
                continue
            a1_size = Image.open(p).size
            nb, ml, dk = measure_bright(p)
            a1_bright.append(nb); a1_mean.append(ml); a1_dark.append(dk)

        lv_rows = [r for r in rows if r["level"] == level]
        a2_bright = [r["n_bright_remaining"] for r in lv_rows]
        a2_mean = [r["mean_luminance"] for r in lv_rows]
        a2_dark = [r["dark_pixel_ratio"] for r in lv_rows]

        ref_m, ref_sd = A1_REFERENCE[level]
        print(f"{level:>3}% | {'A1 실측':<10} | {str(a1_size):>9} | "
              f"{np.mean(a1_mean):>8.2f} | {np.mean(a1_dark):>7.3f} | "
              f"{np.mean(a1_bright):>9.0f}±{np.std(a1_bright):.0f}"
              f"  (기준 {ref_m}±{ref_sd})")
        print(f"{'':>4} | {'A2 신규':<10} | {str((CANVAS_W, CANVAS_H)):>9} | "
              f"{np.mean(a2_mean):>8.2f} | {np.mean(a2_dark):>7.3f} | "
              f"{np.mean(a2_bright):>9.0f}±{np.std(a2_bright):.0f}")


def make_qa_grid(rows: List[dict]):
    """레벨별 3장씩: Aircraft1(기존) | Aircraft2(신규) 나란히 배치한 QA 그리드."""
    thumb_w, thumb_h = 339, 268  # 원본의 1/2
    label_h = 24
    cols, row_gap = 6, 8
    grid_w = cols * thumb_w + (cols + 1) * 8
    grid_h = len(LEVELS) * (thumb_h + label_h + row_gap) + row_gap
    grid = Image.new("RGB", (grid_w, grid_h), (30, 30, 30))
    draw = ImageDraw.Draw(grid)
    font = None
    for fp in ("/System/Library/Fonts/AppleSDGothicNeo.ttc",  # 한글 지원
               "/System/Library/Fonts/Helvetica.ttc"):
        try:
            font = ImageFont.truetype(fp, 14)
            break
        except OSError:
            continue
    if font is None:
        font = ImageFont.load_default()

    rng = np.random.default_rng(GLOBAL_SEED)
    for ri, level in enumerate(LEVELS):
        picks = sorted(rng.choice(np.arange(1, N_PER_LEVEL + 1), 3, replace=False))
        y = row_gap + ri * (thumb_h + label_h + row_gap)
        for ci in range(cols):
            idx = int(picks[ci % 3])
            if ci < 3:
                path = os.path.join(STIMULI_DIR, f"Aircraft1_{level}%_{idx}.jpg")
                label = f"A1(기존) {level}% #{idx}"
            else:
                path = os.path.join(OUT_DIR, f"Aircraft2_{level}%_{idx}.jpg")
                label = f"A2(신규) {level}% #{idx}"
            x = 8 + ci * (thumb_w + 8)
            grid.paste(Image.open(path).resize((thumb_w, thumb_h)), (x, y + label_h))
            draw.text((x, y + 4), label, fill=(230, 230, 230), font=font)

    out = os.path.join(BASE_DIR, "qa_grid.png")
    grid.save(out)
    print(f"QA 그리드 저장: {out}")


# ---------------------------------------------------------------- 메인
def main():
    print("=== Aircraft2 자극 150장 생성 ===")
    records = generate()
    rows = validate(records)
    compare_with_aircraft1(rows)
    make_qa_grid(rows)
    print("\n[한계 고지] 원본 SynISAR 프레임(회전각별 실제 ISAR 산란 영상)이 없어,")
    print("본 자극의 회전은 단일 뷰 이미지의 2D 평면 회전 근사임.")
    print("기존 stimuli/의 잘못된 Aircraft2 파일은 수정하지 않았으며,")
    print(f"신규 자극은 {OUT_DIR} 에 있음. QA 확인 후 수동 교체 요망.")


if __name__ == "__main__":
    main()
