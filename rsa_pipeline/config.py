"""
OIID RSA 파이프라인 공통 설정 (sub-01 파일럿)
---------------------------------------------
경로만 본인 환경에 맞게 확인하세요. 나머지는 그대로 두면 됩니다.
"""
from pathlib import Path

# ============================================================
# 1. 경로 (외장하드)
# ============================================================
# 다운로드한 최상위 폴더
DATA_ROOT = Path("/Volumes/Extreme SSD/ds005226-download")

SUBJECT = "sub-01"        # 원본/events 폴더 이름
SUBJECT_ZERO = "sub-001"  # 전처리 파일명에 쓰인 이름(0 세 자리)
RUNS = [1, 2]             # 파일럿: 2개 런

# 결과 저장 위치 (용량 작으니 프로젝트 폴더에 저장)
OUT_DIR = Path(__file__).resolve().parent / "outputs"
OUT_DIR.mkdir(exist_ok=True)

# ============================================================
# 2. 파일 경로 규칙 (실제 다운로드 구조에 맞춤)
# ============================================================
def events_path(run: int) -> Path:
    # 예: sub-01/ses-01/func/sub-01_ses-01_task-image_run-01_events.tsv  (run 두 자리)
    return (DATA_ROOT / SUBJECT / "ses-01" / "func" /
            f"{SUBJECT}_ses-01_task-image_run-{run:02d}_events.tsv")

def bold_path(run: int) -> Path:
    # 예: derivatives/.../space-MNI/sub-01/sub-001_task-image_run-1_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz (run 한 자리)
    return (DATA_ROOT / "derivatives" / "pre-processed_data" / "space-MNI" / SUBJECT /
            f"{SUBJECT_ZERO}_task-image_run-{run}_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz")

STIMULI_DIR = DATA_ROOT / "stimuli"
BEHAVIORAL_DIR = DATA_ROOT / "derivatives" / "Behavioral_data"

# ⚠ 데이터셋의 stimuli 폴더는 Aircraft2 자리에 Aircraft1이 중복돼 있음(알려진 문제).
# Aircraft2(가림)는 복원본 v2 폴더에서 불러온다.
AIRCRAFT2_DIR = Path(__file__).resolve().parent.parent / "stimuli_aircraft2_v2"

def stim_path(fname: str) -> Path:
    """이미지 경로: Aircraft2는 복원 폴더, 나머지는 원본 stimuli 폴더."""
    if "Aircraft2" in fname:
        return AIRCRAFT2_DIR / fname
    return STIMULI_DIR / fname

# ============================================================
# 3. 실험 파라미터
# ============================================================
TR = 2.0                                  # 반복시간(초)
HIGH_PASS = 1 / 128                        # 고역통과(초^-1)
HRF_MODEL = "spm"
# events의 levelOfOcclusion 코드 → 퍼센트
OCCLUSION_MAP = {"0.1": 10, "0.75": 70, "0.9": 90}
# events 열 이름(주의: 파일명은 stim_file 열, 항공기 라벨은 stim_lable 열)
COL_IMG = "stim_file"       # 이미지 파일명 (예: Aircraft1_10%_2.jpg)
COL_LABEL = "stim_lable"    # 0=Aircraft A, 1=Aircraft B
COL_OCC = "levelOfOcclusion"

# ============================================================
# 4. 후두엽 ROI (Harvard-Oxford 아틀라스에서 선택할 영역 이름)
# ============================================================
# nilearn Harvard-Oxford cort-maxprob-thr25-2mm 라벨 중 후두엽 계열
OCCIPITAL_LABELS = [
    "Intracalcarine Cortex",
    "Cuneal Cortex",
    "Lingual Gyrus",
    "Occipital Fusiform Gyrus",
    "Supracalcarine Cortex",
    "Occipital Pole",
    "Lateral Occipital Cortex, superior division",
    "Lateral Occipital Cortex, inferior division",
]
