"""과제3 V2/V2b: SmolVLA 눈(SigLIP 12층)에 붙이는 AdaptFormer 병렬 어댑터 — 학습(train_eye.py)과 평가(eval_hooks)가 같이 쓴다.

구조 (층마다):  h = LN2(x);  out = MLP(h) + s · up(ReLU(down(h)))      (AdaptFormer, 병렬)
  - down: 768 → r (Kaiming), up: r → 768 (0으로 시작) → 학습 시작 시점 모델 = baseline과 똑같다.
  - 어댑터는 층의 하위 모듈 `mlp_adapter` 로 붙고, MLP 출력에 forward hook으로 더한다.
    → 원래 가중치 이름(…layers.N.mlp.fc1.weight 등)은 그대로, 새 이름(…layers.N.mlp_adapter.*)만 늘어난다.
  - 평가 때 어댑터를 안 붙이면 from_pretrained(strict=False)가 어댑터 가중치를 조용히 버린다
    → 평가는 반드시 tools/eval_hooks/sitecustomize.py (A3_EVAL_HOOK=1)로 한다.
"""
import json
import math
from pathlib import Path

import torch
from torch import nn

ARGS_FILE = "train_eye_args.json"


class AdaptMLP(nn.Module):
    def __init__(self, d, r, scale, dtype):
        super().__init__()
        self.down = nn.Linear(d, r, dtype=dtype)
        self.up = nn.Linear(r, d, dtype=dtype)
        self.scale = scale
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        h = self.up(torch.relu(self.down(x.to(self.down.weight.dtype))))
        return (self.scale * h).to(x.dtype)


def _hook(layer):
    def fn(module, inputs, output):
        return output + layer.mlp_adapter(inputs[0])
    return fn


def vision_model_of(policy):
    return policy.model.vlm_with_expert.get_vlm_model().vision_model


def split_param_groups(params, special_ids, base_lr, scale):
    """옵티마이저 파라미터를 [나머지 @ base_lr, special_ids @ base_lr × scale] 두 그룹으로 나눈다.

    lerobot 스케줄러는 LambdaLR 이라 그룹마다 같은 배율을 곱한다 → 두 그룹의 스케줄 모양은 같고 크기만 다르다.
    로그의 lr 은 그룹 0 (동작 담당 등 나머지) 값이다.
    """
    params = list(params)
    rest = [x for x in params if id(x) not in special_ids]
    special = [x for x in params if id(x) in special_ids]
    return [{"params": rest}, {"params": special, "lr": base_lr * scale}]


def vision_layer_depth(name, n_layers=12):
    """SigLIP 파라미터 이름 → 층 번호. encoder.layers.i → i, 임베딩 → 0, 그 밖 (post_layernorm 등) → 맨 위 (n_layers − 1)."""
    import re
    m = re.search(r"encoder\.layers\.(\d+)\.", name)
    if m:
        return int(m.group(1))
    if "embeddings" in name:
        return 0
    return n_layers - 1


def llrd_param_groups(params, vision_named, base_lr, scale, decay, n_layers=12):
    """실험 C (사전 등록 6-11 H3): 눈 층별 lr 감소. 맨 위층 = base_lr × scale, 한 층 내려갈 때마다 × decay.

    그룹: [나머지 @ base_lr] + [눈 층 d @ base_lr × scale × decay^(n_layers − 1 − d)] (d = 0..n_layers−1).
    lerobot 스케줄러 (LambdaLR) 는 그룹마다 같은 배율을 곱한다 → 모양은 같고 크기만 층마다 다르다.
    """
    params = list(params)
    depth = {id(p): vision_layer_depth(n, n_layers) for n, p in vision_named}
    groups = [{"params": [x for x in params if id(x) not in depth]}]
    for d in range(n_layers):
        ps = [x for x in params if depth.get(id(x)) == d]
        if ps:
            groups.append({"params": ps, "lr": base_lr * scale * decay ** (n_layers - 1 - d), "a3_depth": d})
    return groups


def add_vision_adapters(policy, dim=64, scale=0.1, dtype="fp32"):
    """눈 12층에 어댑터를 붙인다. 붙인 어댑터 파라미터 수를 돌려준다."""
    vm = vision_model_of(policy)
    ref = next(vm.parameters())
    dt = torch.float32 if dtype == "fp32" else torch.bfloat16
    n = 0
    for layer in vm.encoder.layers:
        if hasattr(layer, "mlp_adapter"):
            raise RuntimeError("adapters already added")
        d = layer.mlp.fc1.in_features
        layer.mlp_adapter = AdaptMLP(d, dim, scale, dt).to(ref.device)
        layer._a3_hook = layer.mlp.register_forward_hook(_hook(layer))
        n += sum(t.numel() for t in layer.mlp_adapter.parameters())
    return n


def adapter_state_keys(policy):
    return [k for k in policy.state_dict() if ".mlp_adapter." in k]


def load_adapter_weights(policy, model_file):
    """model.safetensors 에서 어댑터 가중치만 읽어 넣는다. 하나라도 없으면 에러."""
    from safetensors.torch import load_file
    sd = load_file(str(model_file))
    want = adapter_state_keys(policy)
    missing = [k for k in want if k not in sd]
    if missing or not want:
        raise RuntimeError(f"adapter weights missing in {model_file}: {len(missing)} of {len(want)}")
    own = policy.state_dict()
    with torch.no_grad():
        for k in want:
            own[k].copy_(sd[k].to(own[k].dtype))
    return len(want), sum(sd[k].numel() for k in want)


def find_args(pretrained_dir, levels=3):
    """pretrained_model 폴더부터 위로 올라가며 train_eye_args.json 을 찾는다. (설정 dict, 파일 경로) 또는 (None, None).

    train_eye.py 는 이 파일을 저장되는 pretrained_model 폴더마다 쓴다 (_save_pretrained 패치) → 보통 첫 칸에서 찾는다.
    학습 폴더 맨 위 (<run>/train_eye_args.json, pretrained_model 의 3단계 위)에도 하나 있어서, 없으면 거기까지 올라간다 (예비).
    """
    d = Path(str(pretrained_dir)).expanduser()
    if not d.exists():
        return None, None
    d = d.resolve()  # checkpoints/last → checkpoints/025000
    for _ in range(levels + 1):
        f = d / ARGS_FILE
        if f.exists():
            return json.loads(f.read_text()), f
        d = d.parent
    return None, None


def read_args(pretrained_dir):
    return find_args(pretrained_dir)[0]


def file_has_adapter_weights(model_file):
    """model.safetensors 에 어댑터 가중치 (…mlp_adapter…) 가 들어 있나. 파일이 없으면 False."""
    if not Path(model_file).exists():
        return False
    from safetensors import safe_open
    with safe_open(str(model_file), "pt") as f:
        return any(".mlp_adapter." in k for k in f.keys())
