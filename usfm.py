"""USFM ViT-B (ultrasound foundation model), plain torch, frozen.

Model: USFM_latest.pth from https://github.com/openmedlab/USFM (CC BY-NC 4.0, non-commercial; Jiao et al., Medical Image
Analysis 96, 2024, doi 10.1016/j.media.2024.103202). The network and the input handling follow the official classification
code at commit OFFICIAL_COMMIT (usdsgen/modules/backbone/vision_transformer.py, usdsgen/data/datasets.py), without
mmcv, mmsegmentation or timm. Used as a frozen feature extractor: eval mode, no gradients to the weights.
"""
import hashlib
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
WEIGHTS = HERE / "data" / "models" / "usfm" / "USFM_latest.pth"
# Google Drive publishes no hash, so this is the hash of the file as first downloaded (see README); a different file is refused
SHA256 = "d5fdab3edd140e4ca61471bb4087f91cd7ff2ce270db71b9cab30feda881bd17"
OFFICIAL_COMMIT = "48a3d378f74dc4a73b8ac0f5b6e0beef142c6351"
# official Cls pipeline: PIL bicubic resize to 224 x 224, ImageNet mean and std (configs/experiment/task/Cls.yaml, datasets.py)
SIZE, MEAN, STD = 224, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CONFIG = dict(img_size=SIZE, patch_size=16, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4, init_values=0.1)


def build(img_size=SIZE, patch_size=16, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4, init_values=0.1):
    """BEiT-style ViT: per-block relative position bias, layer scale, no absolute position, mean pooling + fc_norm."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    side = img_size // patch_size
    n_dist = (2 * side - 1) ** 2 + 3  # token pairs, then cls to token, token to cls, cls to cls

    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=False)
            self.q_bias, self.v_bias = nn.Parameter(torch.zeros(embed_dim)), nn.Parameter(torch.zeros(embed_dim))
            self.relative_position_bias_table = nn.Parameter(torch.zeros(n_dist, num_heads))
            coords = torch.stack(torch.meshgrid(torch.arange(side), torch.arange(side), indexing="ij")).flatten(1)
            rel = (coords[:, :, None] - coords[:, None, :]).permute(1, 2, 0) + (side - 1)
            rel[:, :, 0] *= 2 * side - 1
            index = torch.zeros((side * side + 1,) * 2, dtype=torch.long)
            index[1:, 1:] = rel.sum(-1)
            index[0, :], index[:, 0], index[0, 0] = n_dist - 3, n_dist - 2, n_dist - 1
            self.register_buffer("relative_position_index", index, persistent=False)  # rebuilt, never read from the file
            self.proj = nn.Linear(embed_dim, embed_dim)

        def forward(self, x):
            b, n, c = x.shape
            bias = torch.cat((self.q_bias, torch.zeros_like(self.v_bias), self.v_bias))
            q, k, v = F.linear(x, self.qkv.weight, bias).reshape(b, n, 3, num_heads, -1).permute(2, 0, 3, 1, 4)
            rel = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(n, n, -1).permute(2, 0, 1)
            return self.proj(F.scaled_dot_product_attention(q, k, v, attn_mask=rel[None]).transpose(1, 2).reshape(b, n, c))

    class Mlp(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1, self.fc2 = nn.Linear(embed_dim, int(embed_dim * mlp_ratio)), nn.Linear(int(embed_dim * mlp_ratio), embed_dim)

        def forward(self, x):
            return self.fc2(F.gelu(self.fc1(x)))

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm1, self.attn, self.norm2, self.mlp = nn.LayerNorm(embed_dim, eps=1e-6), Attention(), nn.LayerNorm(embed_dim, eps=1e-6), Mlp()
            self.gamma_1, self.gamma_2 = nn.Parameter(init_values * torch.ones(embed_dim)), nn.Parameter(init_values * torch.ones(embed_dim))

        def forward(self, x):
            x = x + self.gamma_1 * self.attn(self.norm1(x))
            return x + self.gamma_2 * self.mlp(self.norm2(x))

    class PatchEmbed(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Conv2d(3, embed_dim, patch_size, patch_size)

    class Backbone(nn.Module):
        """forward: (B, 3, img_size, img_size) normalised -> (B, embed_dim) feature."""

        def __init__(self):
            super().__init__()
            self.patch_embed, self.cls_token = PatchEmbed(), nn.Parameter(torch.zeros(1, 1, embed_dim))
            self.blocks = nn.ModuleList(Block() for _ in range(depth))
            # The official fc_norm starts as a plain LayerNorm, and USFM_latest.pth has no weights for it (it has a pretraining
            # `norm` the official classifier ignores). Without an affine part nothing is missing; the probe's standardisation
            # would cancel a per-channel scale and shift anyway.
            self.fc_norm = nn.LayerNorm(embed_dim, eps=1e-6, elementwise_affine=False)
            self.side = side

        def tokens(self, x):
            """(B, 1 + side*side, embed_dim) after the last block: the cls token, then the patches in row order."""
            x = self.patch_embed.proj(x).flatten(2).transpose(1, 2)
            x = torch.cat((self.cls_token.expand(len(x), -1, -1), x), 1)
            for block in self.blocks:
                x = block(x)
            return x

        def forward(self, x):
            return self.fc_norm(self.tokens(x)[:, 1:].mean(1))

    return Backbone()


def adopt(model, state: dict) -> list[str]:
    """Load the checkpoint's backbone into model; raise if any weight of the model is missing or has another shape.

    Returns the checkpoint keys the model does not use (the head, anything from pretraining). The official code expands a
    shared relative position table into every block; a checkpoint with per-block tables is taken as it is.
    """
    state = dict(state)
    shared = state.pop("rel_pos_bias.relative_position_bias_table", None)
    for key in [k for k in state if k.endswith("relative_position_index")]:
        del state[key]  # rebuilt by the model
    if shared is not None:
        for i in range(len(model.blocks)):
            state.setdefault(f"blocks.{i}.attn.relative_position_bias_table", shared.clone())
    own = model.state_dict()
    missing = sorted(set(own) - set(state))
    wrong = sorted(k for k in own if k in state and tuple(state[k].shape) != tuple(own[k].shape))
    if missing or wrong:
        raise ValueError(f"checkpoint does not fit the model: missing {missing}; wrong shape "
                         f"{[(k, tuple(state[k].shape), tuple(own[k].shape)) for k in wrong]}")
    model.load_state_dict({k: state[k] for k in own})
    return sorted(set(state) - set(own))


def load_backbone(path: Path = WEIGHTS, sha256: str | None = None):
    """(frozen eval model, unused checkpoint keys). The file must match the pinned hash and is read by torch's weights_only loader."""
    import torch

    want = SHA256 if sha256 is None else sha256
    got = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if got != want:
        raise SystemExit(f"{path} is not the pinned checkpoint (sha256 {got}, pinned {want or 'nothing'})")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(ck, dict) or not all(isinstance(v, torch.Tensor) for v in ck.values()):
        raise SystemExit(f"{path}: expected a plain state dict of tensors, got {type(ck).__name__} with keys "
                         f"{list(ck)[:10] if isinstance(ck, dict) else ''}")
    model = build(**CONFIG)
    unused = adopt(model, ck)
    for p in model.parameters():
        p.requires_grad_(False)
    return model.eval(), unused


def prepare(path) -> np.ndarray:
    """Image file -> (3, SIZE, SIZE) float32, as the official classification pipeline: RGB, bicubic resize, ImageNet mean/std."""
    from PIL import Image

    img = Image.open(path).convert("RGB").resize((SIZE, SIZE), Image.BICUBIC)
    a = np.asarray(img, np.float32).transpose(2, 0, 1) / 255
    return (a - np.array(MEAN, np.float32)[:, None, None]) / np.array(STD, np.float32)[:, None, None]


def features(model, images: np.ndarray, batch: int = 16) -> np.ndarray:
    """(N, 3, SIZE, SIZE) -> (N, embed_dim) frozen features."""
    import torch

    out = []
    with torch.no_grad():
        for i in range(0, len(images), batch):
            out.append(model(torch.from_numpy(images[i:i + batch])).numpy())
    return np.concatenate(out)
