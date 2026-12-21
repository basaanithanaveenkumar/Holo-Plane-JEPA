import pytest
import torch

from holo_plane_jepa.nn.blocks.encoders.transformer_block import TransformerBlock
from holo_plane_jepa.nn.blocks.encoders.vision_transformer import VisionTransformer
from holo_plane_jepa.nn.layers.attention.multi_head_self_attention import MultiHeadSelfAttention
from holo_plane_jepa.nn.layers.embeddings.patch_embed import PatchEmbed
from holo_plane_jepa.nn.layers.feedforward.feed_forward import FeedForward


def test_patch_embed_output_shape_and_divisibility_check() -> None:
    """PatchEmbed converts BCHW images into BND patch tokens."""
    embed = PatchEmbed(img_size=64, patch_size=8, in_channels=3, embed_dim=96)
    x = torch.randn(2, 3, 64, 64)
    tokens = embed(x)
    assert tokens.shape == (2, 64, 96)

    with pytest.raises(ValueError, match="divisible"):
        PatchEmbed(img_size=65, patch_size=8, in_channels=3, embed_dim=96)


def test_attention_and_feedforward_shapes() -> None:
    """Attention and FeedForward preserve (B, N, D) tensor shapes and expose details."""
    attn = MultiHeadSelfAttention(embed_dim=96, num_heads=4)
    mlp = FeedForward(embed_dim=96, mlp_ratio=4.0)
    x = torch.randn(2, 16, 96)

    assert attn(x).shape == (2, 16, 96)
    details = attn(x, return_details=True)
    assert set(details.keys()) == {"q", "key", "value", "weights", "out"}
    assert details["q"].shape == (2, 4, 16, 24)
    assert details["weights"].shape == (2, 4, 16, 16)
    assert details["out"].shape == (2, 16, 96)
    assert mlp(x).shape == (2, 16, 96)

    with pytest.raises(ValueError, match="divisible"):
        MultiHeadSelfAttention(embed_dim=96, num_heads=5)


def test_transformer_block_preserves_shape_and_backpropagates() -> None:
    """TransformerBlock outputs (B, N, D) and passes gradients to inputs."""
    block = TransformerBlock(embed_dim=96, num_heads=4, mlp_ratio=2.0)
    x = torch.randn(2, 16, 96, requires_grad=True)
    out = block(x)
    assert out.shape == (2, 16, 96)

    out.sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


def test_vit_full_and_masked_context_forward() -> None:
    """VisionTransformer supports full-image tokens and visible-index subsets."""
    vit = VisionTransformer(
        img_size=64,
        patch_size=8,
        in_channels=3,
        embed_dim=96,
        depth=2,
        num_heads=4,
    )
    images = torch.randn(2, 3, 64, 64)

    full_tokens = vit(images)
    assert full_tokens.shape == (2, 64, 96)

    keep_indices = torch.tensor([[0, 1, 5, 10], [2, 4, 8, 12]], dtype=torch.long)
    ctx_tokens = vit(images, keep_indices=keep_indices)
    assert ctx_tokens.shape == (2, 4, 96)
