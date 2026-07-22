#!/usr/bin/env bash
# =====================================================================
# ds005226 (OpenNeuro) — 검증된 안전 피험자 28명만 내려받기 + 자체 검증
#   macOS 기본 bash 3.2 호환 (연상배열 미사용)
# ---------------------------------------------------------------------
# 안전 목록: sub-01~09, sub-14~30, sub-42, sub-43 = 28명
# 제외: sub-10/11(누락), sub-12/13(손상), sub-31~41 · sub-44~65(중복)
# 실행: Mac 터미널(인터넷 O)에서  bash download_safe_subjects.sh
# 사전: brew install awscli
# =====================================================================
set -eu
DEST="/Volumes/Extreme SSD/ds005226-download"     # ← 외장하드 이름 다르면 여기 수정
BUCKET="s3://openneuro.org/ds005226"
REGION="us-east-1"
AWS="aws s3 --no-sign-request --region $REGION"

# 안전 목록(두 자리 zero-pad)
SAFE=""
for n in 1 2 3 4 5 6 7 8 9 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 42 43; do
  SAFE="$SAFE $(printf '%02d' "$n")"
done
echo "대상 28명:$SAFE"
mkdir -p "$DEST"

# ---------------------------------------------------------------------
# [0] 중복/누락 자체 검증 — head-object로 ETag만 조회 (다운로드 없음)
#     같은 ETag가 다시 나오면 앞 피험자의 중복본이라는 뜻.
# ---------------------------------------------------------------------
echo
echo "===== ETag 중복 검증 (헤더만 조회, 1~2분 소요) ====="
TMP="$(mktemp)"
for s in $(seq -w 1 65); do
  z="0$s"                                   # 01 -> 001
  key="ds005226/derivatives/pre-processed_data/space-MNI/sub-$s/sub-${z}_task-image_run-1_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz"
  et=$(aws s3api head-object --no-sign-request --region "$REGION" \
        --bucket openneuro.org --key "$key" \
        --query ETag --output text 2>/dev/null || echo "MISSING")
  echo "$s $et" >> "$TMP"
done
# awk로 중복/누락 판정 (연상배열 대신)
awk '{
  if ($2=="MISSING") { print "sub-"$1"  (누락)"; next }
  if (seen[$2]!="")   { print "sub-"$1"  == 중복 of sub-"seen[$2]"   ETag="$2 }
  else { seen[$2]=$1; print "sub-"$1"  고유   ETag="$2 }
}' "$TMP"
rm -f "$TMP"
echo "===== 위에서 '고유'로 나온 피험자가 SAFE와 일치하는지 확인하세요 ====="
echo

# ---------------------------------------------------------------------
# [1] 실제 다운로드 (안전 목록만)
# ---------------------------------------------------------------------
for s in $SAFE; do
  z="0$s"
  echo "--- sub-$s 내려받는 중 ---"
  # (a) 원본 events
  $AWS sync "$BUCKET/sub-$s/" "$DEST/sub-$s/" \
      --exclude "*" --include "*events.tsv" --include "*bold.json" || true
  # (b) 전처리 BOLD (run-1, run-2)
  $AWS sync "$BUCKET/derivatives/pre-processed_data/space-MNI/sub-$s/" \
      "$DEST/derivatives/pre-processed_data/space-MNI/sub-$s/" \
      --exclude "*" --include "*task-image*preproc_bold.nii.gz" || true
done

# (c) 행동 데이터 전체
echo "--- Behavioral_data 내려받는 중 ---"
$AWS sync "$BUCKET/derivatives/Behavioral_data/" "$DEST/derivatives/Behavioral_data/" \
    --exclude "*" --include "*.csv" || true

echo
echo "완료. 다음: cd rsa_pipeline/pipeline_multi && python 01_betas_multi.py"
