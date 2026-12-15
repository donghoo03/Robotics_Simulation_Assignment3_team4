# RB-Y1 SmolVLA 성공률 향상 연구 (4조)

`cailab-hy/lightwheel_rby1_transfer`(커밋 `6e869d5`) 기준으로 바꾸거나 추가한 파일만 담았다. 이 저장소의 파일을 실습 저장소의 같은 경로에 덮어쓰면 된다.

## 최종 모델

- 가중치: 이 저장소의 `pretrained_model` 폴더 (Git LFS, `model.safetensors` 907 MB). 받기 전에 `git lfs install`을 한 번 실행한다.
- 평가 결과 (공개 seed 100000 ~ 100049, task당 50판, 2번 평가): 423 / 500, 424 / 500 (평균 84.7%)

| 조건 | 성공 / 500 | 평균 성공률 |
|---|---|---|
| Baseline | 279 | 55.8% |
| FP32 master + vision 학습 | 384 | 76.8% |
| + LPF (평가) | 404 | 80.8% |
| + 시범 수정 (최종) | 423.5 | 84.7% |

## 바꾼 것

| 파일 | 내용 |
|---|---|
| `project3/train_eye.py`, `project3/eye_adapters.py` | 학습 런처. 가중치 원본을 FP32로 두고(`--master-fp32`) vision encoder까지 학습(`--vision full`). 계산과 저장은 bf16 그대로이고, LeRobot 소스는 고치지 않는다. |
| `project3/train_V1.sh` | 위 런처를 최종 설정으로 실행하는 스크립트 |
| `vla_lab/eval_lowpass.sh`, `vla_lab/scripts/eval_lowpass.py`, `vla_lab/scripts/eval_boundary_slew.py` | 평가 때 팔 관절 목표에 low-pass filter(EMA, α 0.45)를 적용. `eval_smolvla.py`를 그대로 실행하면서 로봇에 보내는 팔 목표만 거른다. 장면, 카메라, 15 fps, 성공 판정, 최대 step, seed는 같다. |
| `vla_lab/scripts/oracle.py` | T9 두 번째 밀기 높이를 환경 변수 `T9_PUSH_DZ`로 낮출 수 있게 함(기본 0 = 원본과 같음). `T4_PULL`, `T9_PUSH_DX`는 실험용이며 최종 모델에는 기본값을 썼다. |

## 재현 순서

모든 명령은 실습 매뉴얼의 conda 환경(`lerobot-arena`)에서, `lightwheel_rby1_transfer` 폴더에서 실행한다.

### 1. 데이터 (시범 550개, seed 0 ~ 9999 범위)

```bash
D=~/datasets/vla_lab

# T1 ~ T8, T10: 실습 매뉴얼 그대로 50개씩
for T in T1 T2 T3 T4 T5 T6 T7 T8 T10; do
  ./vla_lab/collect_oracle.sh --task $T --num-demos 50 --output $D/$T/oracle
  ./export_dataset.sh --output $D/$T/oracle --format rby1 --validate
done

# T9: 두 번째 밀기를 3 cm 낮춘 시범 50개 (원래 T9 시범은 쓰지 않는다)
T9_PUSH_DZ=0.03 ./vla_lab/collect_oracle.sh --task T9 --num-demos 50 --seed-start 0 --output $D/T9/oracle_dz03
./export_dataset.sh --output $D/T9/oracle_dz03 --format rby1 --validate

# T3: 시범 50개 추가 (T3 합계 100개)
./vla_lab/collect_oracle.sh --task T3 --num-demos 50 --seed-start 100 --output $D/T3/oracle_more
./export_dataset.sh --output $D/T3/oracle_more --format rby1 --validate

# 합치기
./run_python.sh vla_lab/scripts/merge_datasets.py \
  --inputs $D/T{1,2,3,4,5,6,7,8}/oracle $D/T9/oracle_dz03 $D/T10/oracle $D/T3/oracle_more \
  --output $D/merged/RBY1-T1-T10-Oracle-t9dz03-t3x100
```

task별 시범 수: T3 100개, 나머지 50개씩. 합계 550개.

### 2. 학습

```bash
bash project3/train_V1.sh ~/vla_lab_runs/smolvla_final ~/datasets/vla_lab/merged/RBY1-T1-T10-Oracle-t9dz03-t3x100
```

- `lerobot/smolvla_base`에서 시작, seed 1000, batch 16 (8 + 8로 나눠 계산), 25,000 step, 마지막 checkpoint 사용
- 학습 시간 12시간 29분 (RTX 4060 Ti 8 GB), 최대 VRAM 6,940 MiB

### 3. 평가

```bash
git lfs install
git clone https://github.com/donghoo03/Robotics_Simulation_Assignment3_team4.git ~/team4_submission
cp ~/team4_submission/vla_lab/eval_lowpass.sh vla_lab/
cp ~/team4_submission/vla_lab/scripts/eval_lowpass.py ~/team4_submission/vla_lab/scripts/eval_boundary_slew.py vla_lab/scripts/
./vla_lab/eval_lowpass.sh --policy-path ~/team4_submission/pretrained_model --output ~/vla_lab_runs/team4_final_eval --alpha 0.45
```

`eval_smolvla.sh`와 인자가 같고 `--alpha 0.45`만 추가된다. 평가 최대 VRAM 4,762 MiB.
