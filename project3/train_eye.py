"""과제3 3~5단계 학습 런처: 정밀도(bf16/fp32) × 학습 범위(동작 / 눈+동작 / 눈 어댑터+동작).

LeRobot 소스는 고치지 않는다. 이 스크립트 안에서만, 실행 중에 몇 군데를 바꿔 끼운 뒤
vla_lab/train_smolvla.sh 와 똑같은 기본 인자로 lerobot-train 을 돌린다.

  cd ~/lightwheel_rby1_transfer
  RBY1_PYTHON=~/miniforge3/envs/lerobot-vla3/bin/python ./run_python.sh \
      ~/IsaacLab_RS/RS_수업자료/과제3/tools/train_eye.py --vision full --master-fp32 --grad-ckpt \
      --max-vram-gb 7.3 -- --output_dir=$HOME/vla_lab_runs/<이름> [lerobot-train 인자 덮어쓰기]

조건 (문서 6-5 표)
  baseline                 --vision none                 (= 조교 설정, bf16 동작만)
  C   fp32 동작            --vision none    --master-fp32
  V1  fp32 눈+동작         --vision full    --master-fp32 [--grad-ckpt]
  V1b bf16 눈+동작         --vision full                  [--grad-ckpt]
  V2  fp32 눈 어댑터+동작  --vision adapter --master-fp32 [--grad-ckpt]
  V2b bf16 눈 어댑터+동작  --vision adapter --adapter-dtype bf16 [--grad-ckpt]

옵션의 뜻
  --vision none     눈은 baseline처럼 얼림.
  --vision full     눈(vision_model, 12층, 86,433,024개)도 학습. 언어(2.52억)·눈→언어 연결(0.12억)은 그대로 얼림
                    (설정 플래그만 바꾸면 언어까지 풀린다, 문서 6-3).
  --vision adapter  눈은 얼리고, 눈 12층의 MLP 옆에 AdaptFormer 병렬 어댑터를 붙여 그것만 학습.
                    x → LN2 → [MLP(x) + s·up(ReLU(down(x)))] , down 768→r, up r→768 (up은 0으로 시작 → 시작 모델 = baseline).
  --master-fp32     학습되는 bf16 가중치(동작 담당, 눈) 모두에 fp32 원본을 두고 거기에 갱신을 쌓는다 (혼합 정밀도의 표준 방식).
                    계산(forward/backward)은 baseline과 같은 bf16. 저장되는 모델도 bf16 → 평가 조건은 같다.
                    빼면 baseline처럼 bf16 가중치에 바로 더한다 (작은 갱신이 반올림으로 사라짐, 문서 5-3).
  --grad-ckpt       눈 12층에 gradient checkpointing. 결과(수학)는 같고, 메모리를 아끼는 대신 느려진다.

나머지 학습 조건은 train_smolvla.sh 기본값 그대로: seed 1000, batch 16, 25,000 step, lr 1e-4 → 2.5e-6 (cosine),
데이터 500개, rename_map. 사전 점검은 `--steps=30 --log_freq=5 --save_checkpoint=false` 처럼 짧게 덮어쓴다.
"""
import argparse
import atexit
import functools
import json
import math
import os
import sys

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--vision", choices=["none", "full", "adapter"], default="none")
p.add_argument("--master-fp32", action="store_true")
p.add_argument("--grad-ckpt", action="store_true")
p.add_argument("--adapter-dim", type=int, default=64)
p.add_argument("--adapter-scale", type=float, default=0.1)
p.add_argument("--adapter-dtype", choices=["fp32", "bf16"], default="fp32")
p.add_argument("--max-vram-gb", type=float, default=7.0)
p.add_argument("--micro-batch", type=int, default=0,
               help="0 = batch를 한 번에 (baseline). 8이면 batch 16을 8씩 두 번 나눠 기울기를 더한 뒤 한 번 갱신. "
                    "SmolVLA 손실은 batch 전체 단순 평균이라 수학적으로 같은 batch 16 (bf16 기울기 합의 반올림만 조금 다름).")
p.add_argument("--vision-lr-scale", type=float, default=1.0,
               help="--vision full 일 때만: 눈 가중치 lr = 동작 담당 lr × 이 값 (스케줄 모양은 같음). "
                    "1.0 = 같은 lr (기본, 11/26 승인된 설계). 0.1 = 1/10 (Diffusion Policy 방식, 6-8).")
p.add_argument("--vision-llrd", type=float, default=0.0,
               help="--vision full 일 때만 (실험 C, 6-11 H3): 눈 층별 lr 감소. 맨 위층 = 동작 lr × vision-lr-scale, "
                    "한 층 내려갈 때마다 × 이 값 (임베딩 = 0층). 0 = 끔 (기본, 기존 조건 그대로).")
a, rest = p.parse_known_args()
rest = rest[1:] if rest and rest[0] == "--" else rest
if a.vision_lr_scale != 1.0 and a.vision != "full":
    p.error("--vision-lr-scale 는 --vision full 에서만 쓴다")
if a.vision_llrd and a.vision != "full":
    p.error("--vision-llrd 는 --vision full 에서만 쓴다")

import torch  # noqa: E402
from torch import nn  # noqa: E402

total = torch.cuda.get_device_properties(0).total_memory
fraction = min(1.0, a.max_vram_gb * 1024 ** 3 / total)
torch.cuda.set_per_process_memory_fraction(fraction, 0)
print(f"[train_eye] vision={a.vision} master_fp32={a.master_fp32} grad_ckpt={a.grad_ckpt} "
      f"adapter=(r {a.adapter_dim}, s {a.adapter_scale}, {a.adapter_dtype}) vision_lr_scale={a.vision_lr_scale} "
      f"VRAM cap {a.max_vram_gb} GB of {total / 1024 ** 3:.1f} GB (fraction {fraction:.3f})", flush=True)


@atexit.register
def report():
    print(f"PEAK torch reserved {torch.cuda.max_memory_reserved() / 1024 ** 3:.2f} GB, "
          f"allocated {torch.cuda.max_memory_allocated() / 1024 ** 3:.2f} GB", flush=True)


from lerobot.optim import optimizers as OPT  # noqa: E402
from lerobot.policies.smolvla import smolvlm_with_expert as SWE  # noqa: E402


def enable_vision_ckpt(vm):
    from torch.utils.checkpoint import checkpoint
    fn = functools.partial(checkpoint, use_reentrant=False)
    for layer in vm.encoder.layers:  # SmolVLMEncoderLayer = transformers GradientCheckpointingLayer
        layer.gradient_checkpointing = True
        layer._gradient_checkpointing_func = fn


# 1) 학습 대상: baseline 규칙(동작 담당만 학습)을 먼저 적용한 뒤, --vision full 이면 눈만 다시 푼다.
_orig_set_requires_grad = SWE.SmolVLMWithExpertModel.set_requires_grad


def set_requires_grad(self):
    _orig_set_requires_grad(self)
    if a.vision != "full":
        return
    vm = self.get_vlm_model().vision_model
    for prm in vm.parameters():
        prm.requires_grad = True
    if a.grad_ckpt:
        enable_vision_ckpt(vm)
    n = sum(prm.numel() for prm in vm.parameters())
    print(f"[train_eye] vision trainable {n:,} params ({next(vm.parameters()).dtype}), "
          f"layers {len(vm.encoder.layers)}", flush=True)


SWE.SmolVLMWithExpertModel.set_requires_grad = set_requires_grad

# 2) baseline은 학습 중에도 VLM 전체를 eval 모드로 둔다. 눈을 학습하거나 어댑터를 쓸 때는 눈을 train 모드로
#    (checkpointing이 train 모드에서만 켜진다. SigLIP dropout은 0.0이라 출력은 같다).
_orig_train = SWE.SmolVLMWithExpertModel.train


def train(self, mode: bool = True):
    _orig_train(self, mode)
    if a.vision != "none":
        self.get_vlm_model().vision_model.train(mode)
    return self


SWE.SmolVLMWithExpertModel.train = train


# 3) AdaptFormer 병렬 어댑터 (눈 12층의 MLP 옆). 구현은 tools/eye_adapters.py (평가 훅과 같이 씀).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eye_adapters as EA  # noqa: E402


def add_vision_adapters(policy):
    n = EA.add_vision_adapters(policy, a.adapter_dim, a.adapter_scale, a.adapter_dtype)
    vm = EA.vision_model_of(policy)
    if a.grad_ckpt:
        enable_vision_ckpt(vm)
    print(f"[train_eye] AdaptFormer adapters: {len(vm.encoder.layers)} layers, {n:,} params ({a.adapter_dtype}), "
          f"base vision frozen", flush=True)


# 저장되는 pretrained_model 폴더마다 이 실행의 옵션(train_eye_args.json)을 같이 남긴다 (평가 훅이 읽음).
from lerobot.policies import pretrained as PRE  # noqa: E402

_orig_save_pretrained = PRE.PreTrainedPolicy._save_pretrained


def _save_pretrained(self, save_directory):
    _orig_save_pretrained(self, save_directory)
    with open(os.path.join(str(save_directory), EA.ARGS_FILE), "w") as f:
        json.dump(vars(a), f, indent=1)


PRE.PreTrainedPolicy._save_pretrained = _save_pretrained


# 4) 옵티마이저: --master-fp32 이면 학습되는 bf16 가중치마다 fp32 원본을 두는 AdamW.
class AdamWMasterFP32(torch.optim.AdamW):
    """bf16 가중치 p 대신 fp32 사본 m을 갱신하고, 매 step 끝에 p ← round_bf16(m).

    - 기울기: 역전파로 p.grad(bf16)가 생기면 (클리핑 뒤) step()에서 m.grad = p.grad.float(), p.grad = None.
    - Adam 모멘트도 m과 같은 fp32. 체크포인트의 optimizer state 에는 m의 모멘트가 저장된다.
      (이어하기 때 m 값 자체는 bf16 p에서 다시 만든다 → bf16 한 칸보다 작은 나머지만 잃는다.)
    """

    def __init__(self, params, **kw):
        super().__init__(params, **kw)
        self._pairs = []
        for g in self.param_groups:
            new = []
            for prm in g["params"]:
                if prm.requires_grad and prm.dtype in (torch.bfloat16, torch.float16):
                    m = prm.detach().clone().float().requires_grad_(True)
                    self._pairs.append((prm, m))
                    new.append(m)
                else:
                    new.append(prm)
            g["params"] = new
        n = sum(m.numel() for _, m in self._pairs)
        print(f"[train_eye] AdamWMasterFP32: fp32 master for {len(self._pairs)} tensors, {n:,} params", flush=True)

    @torch.no_grad()
    def step(self, closure=None):
        for prm, m in self._pairs:
            if prm.grad is None:
                m.grad = None
            else:
                m.grad = prm.grad.float()
                prm.grad = None
        loss = super().step(closure)
        for prm, m in self._pairs:
            prm.copy_(m)
        return loss


_orig_build = OPT.AdamWConfig.build
_VISION_IDS = None  # --vision-lr-scale != 1 이면 make_optimizer_and_scheduler 에서 채움 (눈 가중치 id)
_VISION_NAMED = None  # --vision-llrd 이면 (이름, 파라미터) 목록


def build(self, params):
    if _VISION_NAMED:
        params = EA.llrd_param_groups(params, _VISION_NAMED, self.lr, a.vision_lr_scale, a.vision_llrd)
        print(f"[train_eye] param groups (llrd {a.vision_llrd}): rest {sum(x.numel() for x in params[0]['params']):,} @ lr {self.lr}; "
              + ", ".join(f"L{g['a3_depth']} {sum(x.numel() for x in g['params']):,} @ {g['lr']:.2e}" for g in params[1:]), flush=True)
        for g in params[1:]:
            g.pop("a3_depth")
    elif _VISION_IDS:
        params = EA.split_param_groups(params, _VISION_IDS, self.lr, a.vision_lr_scale)
        print(f"[train_eye] param groups: rest {sum(x.numel() for x in params[0]['params']):,} @ lr {self.lr}, "
              f"vision {sum(x.numel() for x in params[1]['params']):,} @ lr {params[1]['lr']}", flush=True)
    if a.master_fp32:
        from dataclasses import asdict
        kwargs = asdict(self)
        kwargs.pop("grad_clip_norm")
        opt = AdamWMasterFP32(params, **kwargs)
    else:
        opt = _orig_build(self, params)
    trainable = {}
    for g in opt.param_groups:
        for prm in g["params"]:
            if prm.requires_grad:
                trainable[str(prm.dtype)] = trainable.get(str(prm.dtype), 0) + prm.numel()
    print(f"[train_eye] optimizer trainable params by dtype: {trainable}", flush=True)
    return opt


OPT.AdamWConfig.build = build

# 5) vla_lab/train_smolvla.sh 의 기본 인자 그대로 (뒤에 오는 rest 가 덮어씀).
dataset_root = os.environ.get("VLA_DATASET_ROOT") or os.path.join(
    os.environ.get("RBY1_DATASETS_ROOT", os.path.expanduser("~/datasets")), "vla_lab/merged/RBY1-T1-T10-Oracle")
DEFAULTS = [
    "--policy.path=lerobot/smolvla_base",
    "--policy.device=cuda",
    "--policy.push_to_hub=false",
    "--policy.scheduler_decay_steps=25000",
    "--dataset.repo_id=local/RBY1-T1-T10-Oracle",
    f"--dataset.root={dataset_root}",
    '--rename_map={"observation.images.front": "observation.images.camera1", '
    '"observation.images.left": "observation.images.camera2", "observation.images.right": "observation.images.camera3"}',
    "--batch_size=16",
    "--steps=25000",
    "--save_freq=5000",
    "--log_freq=100",
    "--num_workers=4",
    "--seed=1000",
    "--wandb.enable=false",
]
if a.vision == "full":
    DEFAULTS.append("--policy.freeze_vision_encoder=false")  # 기록용 (실제 학습 대상은 위 1)에서 정함)
if any(x.startswith("--resume=true") for x in rest):
    # 재개 (11/30 사고 뒤 추가): --policy.path 가 있으면 lerobot 이 체크포인트 대신 원래 모델에서 시작한다 → 뺀다.
    # 나머지 기본값은 저장된 train_config.json 과 같은 값이라 그대로 둔다.
    DEFAULTS = [x for x in DEFAULTS if not x.startswith("--policy.path=")]
if any(x.startswith("--policy.path=") for x in rest):
    # 12/8 합치기 M1 (통합문서 6-24): 다른 시작 모델 (근우님 state34) 을 줄 때.
    # lerobot 은 같은 인자가 두 번 오면 앞의 것을 쓴다 (configs/parser.py parse_arg) → 기본값을 빼야 rest 의 것이 쓰인다.
    # 12/8 15:39 첫 시험 (logs/56_trial_M1.log) 이 이 때문에 smolvla_base (state 32칸) 로 시작해 멈췄다. 이전 실험들은 이 인자를 안 줘서 영향 없음.
    DEFAULTS = [x for x in DEFAULTS if not x.startswith("--policy.path=")]
sys.argv = ["lerobot-train", *DEFAULTS, *rest]
print("[train_eye] argv:", " ".join(sys.argv[1:]), flush=True)

from lerobot.scripts import lerobot_train as LT  # noqa: E402

_orig_make_opt = LT.make_optimizer_and_scheduler


def make_optimizer_and_scheduler(cfg, policy):
    global _VISION_IDS, _VISION_NAMED
    if a.vision == "adapter":
        add_vision_adapters(policy)
    if a.vision == "full" and a.vision_llrd:
        _VISION_NAMED = list(EA.vision_model_of(policy).named_parameters())
    elif a.vision == "full" and a.vision_lr_scale != 1.0:
        _VISION_IDS = {id(x) for x in EA.vision_model_of(policy).parameters()}
    try:
        os.makedirs(cfg.output_dir, exist_ok=True)
        with open(os.path.join(cfg.output_dir, "train_eye_args.json"), "w") as f:
            json.dump(vars(a), f, indent=1)
    except Exception as e:  # noqa: BLE001
        print(f"[train_eye] could not write train_eye_args.json: {e}", flush=True)
    return _orig_make_opt(cfg, policy)


LT.make_optimizer_and_scheduler = make_optimizer_and_scheduler

# 6) --micro-batch: 메모리가 모자랄 때 batch를 나눠 계산 (기울기 누적). 나머지 순서는 원래 update_policy 그대로.
_orig_update_policy = LT.update_policy


def _split_batch(batch, size):
    """batch를 앞에서부터 size개씩 자른다. 마지막 조각은 더 작을 수 있다. [(조각, 조각 크기), ...], n 을 돌려준다."""
    n = next(v.shape[0] for v in batch.values() if torch.is_tensor(v) and v.dim() > 0)
    starts = list(range(0, n, size))
    chunks = [dict() for _ in starts]
    for key, v in batch.items():
        for i, s in enumerate(starts):
            if (torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == n) or (isinstance(v, (list, tuple)) and len(v) == n):
                chunks[i][key] = v[s:s + size]
            else:
                chunks[i][key] = v
    return [(c, min(size, n - s)) for c, s in zip(chunks, starts)], n


def update_policy(train_metrics, policy, batch, optimizer, grad_clip_norm, accelerator, lr_scheduler=None, lock=None,
                  rabc_weights_provider=None):
    if a.micro_batch <= 0 or rabc_weights_provider is not None:
        return _orig_update_policy(train_metrics, policy, batch, optimizer, grad_clip_norm, accelerator,
                                   lr_scheduler=lr_scheduler, lock=lock, rabc_weights_provider=rabc_weights_provider)
    import time
    from contextlib import nullcontext
    start_time = time.perf_counter()
    policy.train()
    # 에폭 끝 batch는 16보다 작다 (lerobot은 drop_last=False, 이 데이터는 마지막 batch가 11개).
    # 11/27 14:29 V1이 12K step에서 "batch 11 is not divisible by micro-batch 8" 로 멈춰서 고침:
    # 8씩 자르고 남는 조각은 작은 채로 둔다 (11 → 8 + 3).
    # 손실 = 샘플마다 같은 개수 (시간 × 동작 차원) 원소의 평균이라,
    # 조각 손실 × (조각 크기 / n) 의 합 = batch 전체 평균 → 안 나눈 계산 (baseline·C) 과 같은 기울기.
    chunks, n = _split_batch(batch, a.micro_batch)
    loss_total = 0.0
    output_dict = {}
    for chunk, m in chunks:
        with accelerator.autocast():
            loss, output_dict = policy.forward(chunk)
        accelerator.backward(loss * (m / n))
        loss_total += loss.item() * (m / n)
    if grad_clip_norm > 0:
        grad_norm = accelerator.clip_grad_norm_(policy.parameters(), grad_clip_norm)
    else:
        grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), float("inf"), error_if_nonfinite=False)
    with lock if lock is not None else nullcontext():
        optimizer.step()
    optimizer.zero_grad()
    if lr_scheduler is not None:
        lr_scheduler.step()
    if LT.has_method(accelerator.unwrap_model(policy, keep_fp32_wrapper=True), "update"):
        accelerator.unwrap_model(policy, keep_fp32_wrapper=True).update()
    train_metrics.loss = loss_total
    train_metrics.grad_norm = grad_norm.item()
    train_metrics.lr = optimizer.param_groups[0]["lr"]
    train_metrics.update_s = time.perf_counter() - start_time
    return train_metrics, output_dict


LT.update_policy = update_policy
LT.main()
