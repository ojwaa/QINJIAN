
"""
SBD-LWTformer: Stroke-Background Disentanglement LWTformer

Improvements over the original LWTformer:
1. Group-Disentangled Transformer Blocks (GDTB) in the encoder.
2. Mask-guided stroke/background feature separation with multi-scale skeleton heads.
3. Auxiliary disentanglement losses are returned for the training script.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.wavelet_utils import get_filter_tensors
from models.LWTformer import (
    LayerNorm,
    OverlapPatchEmbed,
    Upsample,
    WaveletDownsample,
    SpatialEnhancedAttention,
    WaveletAwareConvGatingAttention,
    FeedForward,
)


class GroupDisentangledSpatialBlock(nn.Module):
    """Spatial block whose FFN channels are split into stroke/background groups."""

    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type):
        super().__init__()
        self.dim = dim
        self.half_dim = dim // 2

        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = SpatialEnhancedAttention(dim, num_heads, bias)

        self.norm_s = LayerNorm(self.half_dim, LayerNorm_type)
        self.norm_b = LayerNorm(self.half_dim, LayerNorm_type)
        self.ffn_s = FeedForward(self.half_dim, ffn_expansion_factor, bias)
        self.ffn_b = FeedForward(self.half_dim, ffn_expansion_factor, bias)

        self.cross_gate = nn.Sequential(
            nn.Conv2d(dim, dim, 1, bias=bias),
            nn.Sigmoid(),
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))

        x_s = x[:, :self.half_dim]
        x_b = x[:, self.half_dim:]

        ffn_s = self.ffn_s(self.norm_s(x_s))
        ffn_b = self.ffn_b(self.norm_b(x_b))

        gates = self.cross_gate(torch.cat([ffn_s, ffn_b], dim=1))
        gate_s, gate_b = gates[:, :self.half_dim], gates[:, self.half_dim:]

        x_s = x_s + ffn_s * (1.0 + gate_b)
        x_b = x_b + ffn_b * (1.0 + gate_s)
        return torch.cat([x_s, x_b], dim=1)


class GroupDisentangledWaveletBlock(nn.Module):
    """Wavelet-aware block with disentangled stroke/background FFN groups."""

    def __init__(self, dim, num_heads, ffn_expansion_factor, bias,
                 LayerNorm_type, dec_lo, dec_hi):
        super().__init__()
        self.dim = dim
        self.half_dim = dim // 2

        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = WaveletAwareConvGatingAttention(
            dim=dim, num_heads=num_heads, bias=bias,
            dec_lo=dec_lo, dec_hi=dec_hi, wavelet='haar'
        )

        self.norm_s = LayerNorm(self.half_dim, LayerNorm_type)
        self.norm_b = LayerNorm(self.half_dim, LayerNorm_type)
        self.ffn_s = FeedForward(self.half_dim, ffn_expansion_factor, bias)
        self.ffn_b = FeedForward(self.half_dim, ffn_expansion_factor, bias)

        self.cross_gate = nn.Sequential(
            nn.Conv2d(dim, dim, 1, bias=bias),
            nn.Sigmoid(),
        )

    def forward(self, x):
        # Keep the same outer residual style as the original WaveletTransformerBlock.
        x_after_attention = x + self.attn(self.norm1(x))

        x_s = x_after_attention[:, :self.half_dim]
        x_b = x_after_attention[:, self.half_dim:]

        ffn_s = self.ffn_s(self.norm_s(x_s))
        ffn_b = self.ffn_b(self.norm_b(x_b))

        gates = self.cross_gate(torch.cat([ffn_s, ffn_b], dim=1))
        gate_s, gate_b = gates[:, :self.half_dim], gates[:, self.half_dim:]

        y_s = ffn_s * (1.0 + gate_b)
        y_b = ffn_b * (1.0 + gate_s)
        y = torch.cat([y_s, y_b], dim=1)
        return y + x


class SkeletonHead(nn.Module):
    """Lightweight skeleton/stroke-mask prediction head."""

    def __init__(self, in_ch, mid_ch=None):
        super().__init__()
        if mid_ch is None:
            mid_ch = max(in_ch // 4, 8)
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, 3, 1, 1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, 1, 1, bias=False),
        )

    def forward(self, x):
        return self.net(x)


def compute_group_losses(stroke_feats, bg_feats):
    """Orthogonality and channel-decorrelation losses for feature groups."""
    ortho_losses = []
    ch_decorr_losses = []

    for f_s, f_b in zip(stroke_feats, bg_feats):
        f_s = f_s.float()
        f_b = f_b.float()
        B, C_half, H, W = f_s.shape

        s_vec = F.normalize(f_s.view(B, C_half, -1).mean(-1), dim=1)
        b_vec = F.normalize(f_b.view(B, C_half, -1).mean(-1), dim=1)
        ortho_losses.append((s_vec * b_vec).sum(dim=1).pow(2).mean())

        s_c = f_s - f_s.mean(dim=[2, 3], keepdim=True)
        b_c = f_b - f_b.mean(dim=[2, 3], keepdim=True)
        s_n = F.normalize(s_c.view(B, C_half, -1), dim=2)
        b_n = F.normalize(b_c.view(B, C_half, -1), dim=2)
        cross_corr = torch.bmm(s_n, b_n.transpose(1, 2))
        ch_decorr_losses.append(cross_corr.pow(2).mean())

    return ortho_losses, ch_decorr_losses


class SBDLWTformer(nn.Module):
    """Stroke-Background Disentanglement LWTformer."""

    def __init__(self,
                 inp_channels=3,
                 out_channels=3,
                 dim=48,
                 enc_blk_num=(4, 6, 6),
                 middle_blk_num=8,
                 dec_blk_num=(6, 6, 4),
                 num_refinement_blocks=4,
                 enc_heads=(1, 2, 4),
                 middle_heads=8,
                 dec_heads=(4, 2, 1),
                 refinement_heads=4,
                 ffn_expansion_factor=2.66,
                 bias=False,
                 LayerNorm_type='BiasFree',
                 wavelet='haar',
                 initialize_wavelet=True,
                 disentangle_start_level=0):
        super().__init__()

        num_enc_levels = len(enc_blk_num)
        self.disentangle_start = disentangle_start_level

        dec_lo, dec_hi, _, _ = get_filter_tensors(wavelet, flip=True)
        if initialize_wavelet:
            self.dec_lo = nn.Parameter(dec_lo, requires_grad=True)
            self.dec_hi = nn.Parameter(dec_hi, requires_grad=True)
        else:
            self.dec_lo = nn.Parameter(torch.rand_like(dec_lo) * 2 - 1, requires_grad=True)
            self.dec_hi = nn.Parameter(torch.rand_like(dec_hi) * 2 - 1, requires_grad=True)

        self.patch_embed = OverlapPatchEmbed(inp_channels, dim)

        # Encoder
        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        chan = dim
        for i, n_blk in enumerate(enc_blk_num):
            use_wavelet = (i > 0)
            use_gdtb = (i >= disentangle_start_level)

            if use_gdtb:
                if use_wavelet:
                    block = GroupDisentangledWaveletBlock
                    self.encoders.append(nn.Sequential(*[
                        block(chan, enc_heads[i], ffn_expansion_factor, bias,
                              LayerNorm_type, self.dec_lo, self.dec_hi)
                        for _ in range(n_blk)
                    ]))
                else:
                    self.encoders.append(nn.Sequential(*[
                        GroupDisentangledSpatialBlock(chan, enc_heads[i], ffn_expansion_factor,
                                                      bias, LayerNorm_type)
                        for _ in range(n_blk)
                    ]))
            else:
                from models.LWTformer import SpatialTransformerBlock, WaveletTransformerBlock
                if use_wavelet:
                    self.encoders.append(nn.Sequential(*[
                        WaveletTransformerBlock(chan, enc_heads[i], ffn_expansion_factor,
                                                bias, LayerNorm_type, self.dec_lo, self.dec_hi)
                        for _ in range(n_blk)
                    ]))
                else:
                    self.encoders.append(nn.Sequential(*[
                        SpatialTransformerBlock(chan, enc_heads[i], ffn_expansion_factor,
                                                bias, LayerNorm_type)
                        for _ in range(n_blk)
                    ]))

            self.downs.append(WaveletDownsample(chan, dec_lo=self.dec_lo, dec_hi=self.dec_hi))
            chan *= 2

        # Middle block: unchanged from LWTformer.
        from models.LWTformer import WaveletTransformerBlock as WTB
        self.middle_blocks = nn.Sequential(*[
            WTB(chan, middle_heads, ffn_expansion_factor, bias,
                LayerNorm_type, self.dec_lo, self.dec_hi)
            for _ in range(middle_blk_num)
        ])

        # Multi-scale full-feature skeleton heads.  Their probabilities guide the
        # auxiliary stroke/background disentanglement losses.
        self.skeleton_heads = nn.ModuleList()
        for i in range(num_enc_levels):
            enc_chan = dim * (2 ** i)
            self.skeleton_heads.append(SkeletonHead(enc_chan) if i >= disentangle_start_level else None)

        # Decoder
        from models.LWTformer import SpatialTransformerBlock as STB
        self.decoders = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.reduce_chan = nn.ModuleList()
        for i, n_blk in enumerate(dec_blk_num):
            self.ups.append(Upsample(chan))
            if i < len(dec_blk_num) - 1:
                self.reduce_chan.append(nn.Conv2d(chan, chan // 2, 1, bias=bias))
                chan //= 2
            else:
                self.reduce_chan.append(nn.Identity())

            self.decoders.append(nn.Sequential(*[
                STB(chan, dec_heads[i], ffn_expansion_factor, bias, LayerNorm_type)
                for _ in range(n_blk)
            ]))

        self.refinement = nn.Sequential(*[
            STB(chan, refinement_heads, ffn_expansion_factor, bias, LayerNorm_type)
            for _ in range(num_refinement_blocks)
        ])
        self.output = nn.Conv2d(chan, out_channels, 3, 1, 1, bias=bias)

    def forward(self, inp_img):
        B = inp_img.shape[0]
        inp_h, inp_w = inp_img.shape[-2:]

        x = self.patch_embed(inp_img)
        enc_feats = []
        stroke_feats = []
        bg_feats = []
        skeleton_preds = []

        for i, (encoder, down) in enumerate(zip(self.encoders, self.downs)):
            x = encoder(x)
            enc_feats.append(x)

            if i >= self.disentangle_start:
                skel_head = self.skeleton_heads[i]
                mask_logits = skel_head(x) if skel_head is not None else None
                stroke_prob = torch.sigmoid(mask_logits) if mask_logits is not None else 1.0

                f_s_raw = x[:, :x.shape[1] // 2]
                f_b_raw = x[:, x.shape[1] // 2:]
                # Data-guided soft routing for auxiliary disentanglement losses.
                f_s = f_s_raw * stroke_prob
                f_b = f_b_raw * (1.0 - stroke_prob)
                stroke_feats.append(f_s)
                bg_feats.append(f_b)
                if mask_logits is not None:
                    skeleton_preds.append(mask_logits)
            else:
                stroke_feats.append(None)
                bg_feats.append(None)
                skeleton_preds.append(None)

            x = down(x)

        x = self.middle_blocks(x)

        valid_s = [s for s in stroke_feats if s is not None]
        valid_b = [b for b in bg_feats if b is not None]
        valid_skels = [s for s in skeleton_preds if s is not None]
        if valid_skels:
            skeleton_pred = F.interpolate(valid_skels[-1], size=(inp_h // 4, inp_w // 4),
                                          mode='bilinear', align_corners=False)
        else:
            skeleton_pred = torch.zeros(B, 1, inp_h // 4, inp_w // 4, device=x.device)

        for decoder, up, enc_skip, reduce_ch in zip(
                self.decoders, self.ups, enc_feats[::-1], self.reduce_chan):
            x = up(x)
            x = torch.cat([x, enc_skip], dim=1)
            x = reduce_ch(x)
            x = decoder(x)

        x = self.refinement(x)
        out = self.output(x) + inp_img
        return out, skeleton_pred, valid_s, valid_b


class DisentanglementLoss(nn.Module):
    """L = lambda_o L_ortho + lambda_c L_channel_decorr + lambda_s L_skeleton."""

    def __init__(self, ortho_weight=0.1, ch_decorr_weight=0.05, skeleton_weight=0.5):
        super().__init__()
        self.ortho_weight = ortho_weight
        self.ch_decorr_weight = ch_decorr_weight
        self.skeleton_weight = skeleton_weight

    def forward(self, ortho_losses, ch_decorr_losses, skeleton_pred, skeleton_gt):
        valid_ortho = [l for l in ortho_losses if isinstance(l, torch.Tensor)]
        valid_ch = [l for l in ch_decorr_losses if isinstance(l, torch.Tensor)]
        l_ortho = sum(valid_ortho) / max(len(valid_ortho), 1)
        l_ch_decorr = sum(valid_ch) / max(len(valid_ch), 1)

        if skeleton_pred.shape[-2:] != skeleton_gt.shape[-2:]:
            skeleton_gt = F.interpolate(skeleton_gt, size=skeleton_pred.shape[-2:],
                                        mode='bilinear', align_corners=False)
        l_skeleton = F.binary_cross_entropy_with_logits(skeleton_pred, skeleton_gt)

        total = (self.ortho_weight * l_ortho +
                 self.ch_decorr_weight * l_ch_decorr +
                 self.skeleton_weight * l_skeleton)
        return total, {
            'l_ortho': l_ortho.detach().item() if hasattr(l_ortho, 'detach') else float(l_ortho),
            'l_ch_decorr': l_ch_decorr.detach().item() if hasattr(l_ch_decorr, 'detach') else float(l_ch_decorr),
            'l_skeleton': l_skeleton.detach().item(),
        }


if __name__ == '__main__':
    model = SBDLWTformer(dim=32, LayerNorm_type='BiasFree', ffn_expansion_factor=2.66, bias=False)
    x = torch.randn(1, 3, 128, 128)
    with torch.no_grad():
        out, skel, s, b = model(x)
    print('Output:', tuple(out.shape), 'Skeleton:', tuple(skel.shape), 'levels:', len(s))
    print('Params(M):', sum(p.numel() for p in model.parameters()) / 1e6)
