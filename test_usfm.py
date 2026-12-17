"""Run: python -m pytest test_usfm.py  (numpy, torch, pytest; no weights, no data, no GPU).

The network itself is checked against the official code in a local run (see README), because that code needs mmcv.
"""
import hashlib

import numpy as np
import pytest
import torch

import usfm

TINY = dict(img_size=32, patch_size=16, embed_dim=16, depth=2, num_heads=2)


def tiny():
    torch.manual_seed(0)
    m = usfm.build(**TINY)
    for p in m.parameters():
        torch.nn.init.normal_(p, std=0.1)
    return m.eval()


def test_parameter_names_are_the_official_ones():
    keys = set(tiny().state_dict())
    assert {"cls_token", "patch_embed.proj.weight", "patch_embed.proj.bias",
            "blocks.1.attn.qkv.weight", "blocks.1.attn.q_bias", "blocks.1.attn.v_bias", "blocks.1.attn.proj.weight",
            "blocks.1.attn.relative_position_bias_table", "blocks.1.gamma_1", "blocks.1.gamma_2",
            "blocks.1.norm1.weight", "blocks.1.norm2.bias", "blocks.1.mlp.fc1.weight", "blocks.1.mlp.fc2.bias"} <= keys
    assert not any("relative_position_index" in k or k.startswith(("head", "fc_norm", "norm")) for k in keys)


def test_full_size_table_has_the_official_shape():
    m = usfm.build(**usfm.CONFIG)
    assert tuple(m.blocks[0].attn.relative_position_bias_table.shape) == (732, 12)  # (2 * 14 - 1) ** 2 + 3
    assert m.fc_norm.weight is None  # nothing in the checkpoint to load into it


def test_feature_is_the_normalised_mean_of_the_patch_tokens():
    m = tiny()
    x = torch.randn(2, 3, 32, 32)
    assert m(x).shape == (2, 16) and m.tokens(x).shape == (2, 5, 16)
    assert torch.allclose(m(x), m.fc_norm(m.tokens(x)[:, 1:].mean(1)))


def test_relative_position_bias_matters():
    m, x = tiny(), torch.randn(1, 3, 32, 32)
    before = m(x)
    m.blocks[0].attn.relative_position_bias_table.data += torch.randn(m.blocks[0].attn.relative_position_bias_table.shape)
    assert not torch.allclose(before, m(x))


def test_adopt_expands_a_shared_table_and_lists_unused_keys():
    src, dst = tiny(), usfm.build(**TINY)
    src.blocks[1].attn.relative_position_bias_table.data = src.blocks[0].attn.relative_position_bias_table.data.clone()
    state = {k: v for k, v in src.state_dict().items() if "relative_position_bias_table" not in k}
    state["rel_pos_bias.relative_position_bias_table"] = src.blocks[0].attn.relative_position_bias_table.data
    state.update({"head.weight": torch.zeros(1, 16), "decoder.x": torch.zeros(1), "blocks.0.attn.relative_position_index": torch.zeros(1)})
    assert usfm.adopt(dst, state) == ["decoder.x", "head.weight"]
    x = torch.randn(1, 3, 32, 32)
    dst.eval()
    assert torch.allclose(src(x), dst(x), atol=1e-6)


def test_adopt_refuses_a_missing_or_misshapen_weight():
    state = dict(tiny().state_dict())
    for drop in ("blocks.1.attn.q_bias", "blocks.1.gamma_2", "cls_token", "patch_embed.proj.bias"):
        broken = {k: v for k, v in state.items() if k != drop}
        with pytest.raises(ValueError, match=drop.replace(".", r"\.")):
            usfm.adopt(usfm.build(**TINY), broken)
    with pytest.raises(ValueError, match="wrong shape"):
        usfm.adopt(usfm.build(**TINY), {**state, "cls_token": torch.zeros(1, 1, 8)})


def test_loader_refuses_other_files_and_pickled_objects(tmp_path):
    f = tmp_path / "w.pth"
    torch.save({"a": torch.zeros(1)}, f)
    with pytest.raises(SystemExit, match="not the pinned"):
        usfm.load_backbone(f, sha256="0" * 64)
    with pytest.raises(SystemExit, match="not the pinned"):
        usfm.load_backbone(f)  # no pin set is a refusal, not a pass
    torch.save({"a": torch.zeros(1), "cfg": object()}, f)
    with pytest.raises(Exception):
        usfm.load_backbone(f, sha256=hashlib.sha256(f.read_bytes()).hexdigest())  # weights_only refuses the object
    torch.save({"a": [1]}, f)
    with pytest.raises(SystemExit, match="plain state dict"):
        usfm.load_backbone(f, sha256=hashlib.sha256(f.read_bytes()).hexdigest())


def test_prepare_resizes_to_224_and_normalises_like_imagenet(tmp_path):
    from PIL import Image

    Image.fromarray(np.full((50, 80), 255, np.uint8)).save(tmp_path / "white.png")
    a = usfm.prepare(tmp_path / "white.png")
    assert a.shape == (3, 224, 224) and a.dtype == np.float32
    assert np.allclose(a[:, 0, 0], (1 - np.array(usfm.MEAN)) / np.array(usfm.STD), atol=1e-5)
