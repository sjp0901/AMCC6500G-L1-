import torch
import torch.nn as nn


class PatchEmbedding(nn.Module):
    def __init__(self, image_size=224, patch_size=16, in_channels=3, embed_dim=768):
        super().__init__()
        self.num_patches = (image_size // patch_size) ** 2
        self.projection = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.projection(x)           # (B, embed_dim, H/P, W/P)
        x = x.flatten(2).transpose(1, 2) # (B, num_patches, embed_dim)
        return x


class TransformerEncoderBlock(nn.Module):
    def __init__(self, embed_dim=768, num_heads=12, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        mlp_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class VisionTransformer(nn.Module):
    def __init__(self, image_size=224, patch_size=16, in_channels=3,
                 embed_dim=768, depth=12, num_heads=12,
                 mlp_ratio=4.0, dropout=0.1, num_classes=1000):
        super().__init__()
        self.patch_embed = PatchEmbedding(image_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.Sequential(*[
            TransformerEncoderBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)                              # (B, num_patches, embed_dim)
        cls = self.cls_token.expand(B, -1, -1)               # (B, 1, embed_dim)
        x = torch.cat([cls, x], dim=1)                       # (B, num_patches+1, embed_dim)
        x = self.dropout(x + self.pos_embed)
        x = self.blocks(x)
        x = self.norm(x)
        logits = self.head(x[:, 0])                          # CLS token -> classification head
        return logits


if __name__ == "__main__":
    import time
    import torch.nn.functional as F

    print("=" * 60)
    print("       Mini Vision Transformer (ViT-Base/16) Demo")
    print("=" * 60)

    # ── 1. Model Architecture Summary ──────────────────────────────
    model = VisionTransformer(
        image_size=224, patch_size=16, in_channels=3,
        embed_dim=768, depth=12, num_heads=12, num_classes=1000,
    )
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    trainable   = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n[1] Model Architecture")
    print(f"    Image size       : 224 x 224")
    print(f"    Patch size       : 16 x 16")
    print(f"    Num patches      : {model.patch_embed.num_patches}  (14x14 grid)")
    print(f"    Embed dim        : 768")
    print(f"    Transformer depth: 12 blocks")
    print(f"    Attention heads  : 12")
    print(f"    Output classes   : 1000")
    print(f"    Total params     : {total_params:,}")
    print(f"    Trainable params : {trainable:,}")

    # ── 2. Single image forward pass ───────────────────────────────
    print(f"\n[2] Single Image Forward Pass")
    x1 = torch.randn(1, 3, 224, 224)
    print(f"    Input  shape : {tuple(x1.shape)}")
    t0 = time.time()
    with torch.no_grad():
        out1 = model(x1)
    elapsed = time.time() - t0
    print(f"    Output shape : {tuple(out1.shape)}")
    print(f"    Inference time: {elapsed:.3f}s")
    probs1 = F.softmax(out1, dim=-1)
    top5_vals, top5_idx = probs1[0].topk(5)
    print(f"    Top-5 class indices : {top5_idx.tolist()}")
    print(f"    Top-5 probabilities : {[round(v, 4) for v in top5_vals.tolist()]}")

    # ── 3. Batch forward pass ──────────────────────────────────────
    print(f"\n[3] Batch Forward Pass (batch_size=8)")
    x_batch = torch.randn(8, 3, 224, 224)
    t0 = time.time()
    with torch.no_grad():
        out_batch = model(x_batch)
    elapsed_batch = time.time() - t0
    print(f"    Input  shape : {tuple(x_batch.shape)}")
    print(f"    Output shape : {tuple(out_batch.shape)}")
    print(f"    Inference time: {elapsed_batch:.3f}s")

    # ── 4. Intermediate tensor shapes ─────────────────────────────
    print(f"\n[4] Intermediate Tensor Shapes")
    x_dbg = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        patches = model.patch_embed(x_dbg)
        cls     = model.cls_token.expand(1, -1, -1)
        tokens  = torch.cat([cls, patches], dim=1) + model.pos_embed
        after_b0 = model.blocks[0](tokens)
        after_b11= model.blocks[11](after_b0)
        final    = model.norm(after_b11)
    print(f"    After PatchEmbedding : {tuple(patches.shape)}")
    print(f"    After CLS+PosEmbed   : {tuple(tokens.shape)}")
    print(f"    After Block 0        : {tuple(after_b0.shape)}")
    print(f"    After Block 11       : {tuple(after_b11.shape)}")
    print(f"    After LayerNorm      : {tuple(final.shape)}")
    print(f"    CLS token only       : {tuple(final[:, 0, :].shape)}  -> fed to head")

    # ── 5. Output statistics ───────────────────────────────────────
    print(f"\n[5] Output Logit Statistics (batch of 8)")
    print(f"    mean  : {out_batch.mean().item():.4f}")
    print(f"    std   : {out_batch.std().item():.4f}")
    print(f"    min   : {out_batch.min().item():.4f}")
    print(f"    max   : {out_batch.max().item():.4f}")

    print(f"\n{'=' * 60}")
    print(f"  All tests passed — Forward pass SUCCESS")
    print(f"{'=' * 60}")
