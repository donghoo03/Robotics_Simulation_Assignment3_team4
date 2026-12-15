#!/usr/bin/env bash
# V1 설정 (fp32 원본 + 눈 학습) 으로 SmolVLA 학습 — 우리 팀 최고 결과 (387/500) 를 낸 설정 그대로.
#
# 사용:
#   bash train_V1.sh <출력폴더> [데이터셋폴더] [lerobot-train 인자 더...]
#
# 예:
#   bash train_V1.sh ~/vla_lab_runs/smolvla_V1                                  # 실습 기본 데이터 (V1 재현)
#   bash train_V1.sh ~/vla_lab_runs/smolvla_merged ~/datasets/<근우님 데이터>      # 다른 데이터에 같은 설정 (합치기)
#   bash train_V1.sh ~/vla_lab_runs/test_merge ~/datasets/<데이터> --steps=30 --log_freq=5 --save_checkpoint=false   # 30 step 시험
#
# - 데이터셋폴더를 안 주면 실습 기본 위치 (~/datasets/vla_lab/merged/RBY1-T1-T10-Oracle).
# - 셋째 인자부터는 lerobot-train 인자로 그대로 넘어가고, 기본값을 덮어쓴다.
# - 실습 레포 위치가 다르면: RBY1_TRANSFER_ROOT=/path/to/lightwheel_rby1_transfer bash train_V1.sh ...
# - Python 환경: 실습 매뉴얼의 conda 환경 (lerobot-arena) 을 켜고 실행하거나 RBY1_PYTHON=/path/to/env/bin/python.
# - 8 GB GPU 기준 옵션 (--grad-ckpt --micro-batch 8 --max-vram-gb 7.3). 결과 (수학) 는 같고 메모리만 아낀다.
#   24 GB 이상 GPU 면 세 옵션을 빼도 된다 (더 빠름). 자세한 뜻은 train_eye.py 맨 위 설명.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:?출력 폴더를 주세요 (예: ~/vla_lab_runs/smolvla_merged)}"
shift
if [[ $# -gt 0 && "$1" != --* ]]; then
  export VLA_DATASET_ROOT="$1"   # train_eye.py 가 이 값을 --dataset.root 로 쓴다
  shift
fi
REPO="${RBY1_TRANSFER_ROOT:-$HOME/lightwheel_rby1_transfer}"
cd "$REPO"
echo "[train_V1] repo $REPO | data ${VLA_DATASET_ROOT:-<실습 기본>} | out $OUT"
./run_python.sh "$HERE/train_eye.py" \
  --vision full --vision-lr-scale 0.1 --master-fp32 \
  --grad-ckpt --micro-batch 8 --max-vram-gb 7.3 \
  -- --output_dir="$OUT" "$@"
