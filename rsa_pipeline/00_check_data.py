"""
[0단계] 데이터 점검 — 경로/파일이 실제로 있고 열리는지 먼저 확인
--------------------------------------------------------------
무거운 분석 전에 이걸 먼저 돌려서 초록불이 다 뜨는지 보세요.
실행:  python 00_check_data.py
"""
import sys
import pandas as pd
import config as C


def ok(msg): print("  ✓", msg)
def bad(msg): print("  ✗", msg)


def main():
    print("=== 0단계: 데이터 점검 ===")
    problems = 0

    print(f"\n[경로] DATA_ROOT = {C.DATA_ROOT}")
    if not C.DATA_ROOT.exists():
        bad("DATA_ROOT 폴더가 없습니다. 외장하드가 연결됐는지, 경로가 맞는지 확인.")
        sys.exit(1)
    ok("DATA_ROOT 존재")

    # events
    print("\n[events 파일]")
    for run in C.RUNS:
        p = C.events_path(run)
        if p.exists():
            ev = pd.read_csv(p, sep="\t")
            n_stim = ev[C.COL_OCC].astype(str).isin(C.OCCLUSION_MAP.keys()).sum()
            ok(f"run-{run}: {p.name}  (자극 시행 {n_stim}개)")
        else:
            bad(f"run-{run} events 없음: {p}"); problems += 1

    # 전처리 BOLD
    print("\n[전처리 BOLD (실제 크기 확인)]")
    for run in C.RUNS:
        p = C.bold_path(run)
        if p.exists():
            size_mb = p.stat().st_size / 1e6
            flag = "정상" if size_mb > 50 else "⚠ 너무 작음(껍데기?)"
            (ok if size_mb > 50 else bad)(f"run-{run}: {size_mb:.0f} MB  [{flag}]")
            if size_mb <= 50:
                problems += 1
        else:
            bad(f"run-{run} BOLD 없음: {p}"); problems += 1

    # stimuli
    print("\n[stimuli 폴더]")
    if C.STIMULI_DIR.exists():
        jpgs = list(C.STIMULI_DIR.glob("*.jpg"))
        ok(f"이미지 {len(jpgs)}개 (예: {[p.name for p in jpgs[:3]]})")
    else:
        bad(f"stimuli 폴더 없음: {C.STIMULI_DIR}"); problems += 1

    print("\n=== 점검 결과 ===")
    if problems == 0:
        print("  🎉 모두 정상. 다음: python 01_fmri_to_betas.py")
    else:
        print(f"  ⚠ 문제 {problems}건. 위 ✗ 항목을 먼저 해결하세요.")


if __name__ == "__main__":
    main()
