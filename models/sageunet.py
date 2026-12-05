"""SAGE-UNet: 3-D U-Net with Squeeze-and-excitation, Atrous (dilated) bottleneck, Ghost convolution
and Edge supervision.  Every component is a switch so that the ablation S0 -> full model is exact:

    conv_type   : 'plain' | 'ghost' (true GhostModule: primary conv + depthwise 'cheap' op, concatenated)
                  | 'ghost_legacy' (3x3x3 conv to C/2 followed by 1x1x1 conv to C; a factorised conv, NOT a Ghost
                  module, kept for comparison) | 'dwsep' (depthwise-separable conv)
    attn        : 'none' | 'se' | 'eca' | 'cbam'   (applied to each encoder skip before pooling)
    dilated_bottleneck : dilation 2 in both bottleneck convs
    edge_channels      : 0 = no boundary head, 1 = whole-tumour outline, 3 = ET / TC / WT outlines
    edge_at_inference  : the boundary head is a training-time auxiliary branch.  By default it is NOT executed
                         (and not counted) in eval mode, so inference cost is that of the segmentation branch.

forward() always returns (seg_logits, edge_logits_or_None) so that all models in this repo share one interface.
Forward hooks are NOT registered by default; use `with FeatureRecorder(model) as rec:` when you need them for figures.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

ACT = nn.GELU


# ------------------------------------------------------------------ lightweight convolutions
class GhostModule3D(nn.Module):
    """Han et al. (2020) GhostNet module in 3-D: `init` intrinsic maps from an ordinary conv,
    the remaining maps from a cheap depthwise conv of the intrinsic maps, concatenated."""

    def __init__(self, in_ch, out_ch, kernel=3, dilation=1, ratio=2, dw_kernel=3):
        super().__init__()
        init_ch = math.ceil(out_ch / ratio)
        new_ch = init_ch * (ratio - 1)
        self.out_ch = out_ch
        self.primary = nn.Sequential(
            nn.Conv3d(in_ch, init_ch, kernel, padding=dilation * (kernel // 2), dilation=dilation, bias=False),
            nn.BatchNorm3d(init_ch), ACT())
        self.cheap = nn.Sequential(
            nn.Conv3d(init_ch, new_ch, dw_kernel, padding=dw_kernel // 2, groups=init_ch, bias=False),
            nn.BatchNorm3d(new_ch), ACT())

    def forward(self, x):
        x1 = self.primary(x)
        return torch.cat([x1, self.cheap(x1)], dim=1)[:, : self.out_ch]


class LegacyGhost3D(nn.Module):
    """Factorised conv: 3x3x3 conv to C/2 then 1x1x1 conv to C (not a Ghost module)."""

    def __init__(self, in_ch, out_ch, kernel=3, dilation=1):
        super().__init__()
        mid = max(1, out_ch // 2)
        self.primary = nn.Sequential(nn.Conv3d(in_ch, mid, kernel, padding=dilation * (kernel // 2),
                                               dilation=dilation, bias=False), nn.BatchNorm3d(mid), ACT())
        self.cheap = nn.Sequential(nn.Conv3d(mid, out_ch, 1, bias=False), nn.BatchNorm3d(out_ch), ACT())

    def forward(self, x):
        return self.cheap(self.primary(x))


class DWSep3D(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, dilation=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_ch, in_ch, kernel, padding=dilation * (kernel // 2), dilation=dilation, groups=in_ch, bias=False),
            nn.Conv3d(in_ch, out_ch, 1, bias=False), nn.BatchNorm3d(out_ch), ACT())

    def forward(self, x):
        return self.net(x)


def conv_bn_act(in_ch, out_ch, dilation=1):
    return nn.Sequential(nn.Conv3d(in_ch, out_ch, 3, padding=dilation, dilation=dilation, bias=False),
                         nn.BatchNorm3d(out_ch), ACT())


class DoubleConv3D(nn.Module):
    """[first conv] -> [standard 3x3x3 conv]; the first conv is the lightweight one when conv_type != 'plain'."""

    def __init__(self, in_ch, out_ch, conv_type="plain", dilation=1):
        super().__init__()
        if conv_type == "plain":
            first = conv_bn_act(in_ch, out_ch, dilation)
        elif conv_type == "ghost":
            first = GhostModule3D(in_ch, out_ch, dilation=dilation)
        elif conv_type == "ghost_legacy":
            first = LegacyGhost3D(in_ch, out_ch, dilation=dilation)
        elif conv_type == "dwsep":
            first = DWSep3D(in_ch, out_ch, dilation=dilation)
        else:
            raise ValueError(conv_type)
        self.double_conv = nn.Sequential(first, conv_bn_act(out_ch, out_ch, dilation))

    def forward(self, x):
        return self.double_conv(x)


# ------------------------------------------------------------------ channel / spatial attention
class SEBlock3D(nn.Module):
    def __init__(self, ch, reduction=16):
        super().__init__()
        r = max(1, min(reduction, ch // 2))
        self.fc = nn.Sequential(nn.Linear(ch, ch // r), ACT(), nn.Linear(ch // r, ch), nn.Sigmoid())

    def forward(self, x):
        s = self.fc(x.mean(dim=(2, 3, 4)))
        return x * s[:, :, None, None, None]


class ECABlock3D(nn.Module):
    def __init__(self, ch, gamma=2, b=1):
        super().__init__()
        k = int(abs(math.log2(ch) / gamma + b / gamma))
        k = k if k % 2 else k + 1
        self.conv = nn.Conv1d(1, 1, k, padding=k // 2, bias=False)

    def forward(self, x):
        s = self.conv(x.mean(dim=(2, 3, 4))[:, None, :])[:, 0]
        return x * torch.sigmoid(s)[:, :, None, None, None]


class CBAM3D(nn.Module):
    def __init__(self, ch, reduction=16, spatial_kernel=7):
        super().__init__()
        r = max(1, min(reduction, ch // 2))
        self.mlp = nn.Sequential(nn.Linear(ch, ch // r), nn.ReLU(inplace=True), nn.Linear(ch // r, ch))
        self.spatial = nn.Conv3d(2, 1, spatial_kernel, padding=spatial_kernel // 2, bias=False)

    def forward(self, x):
        a = self.mlp(x.mean(dim=(2, 3, 4))) + self.mlp(x.amax(dim=(2, 3, 4)))
        x = x * torch.sigmoid(a)[:, :, None, None, None]
        s = torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], dim=1)
        return x * torch.sigmoid(self.spatial(s))


def make_attention(kind, ch):
    return {"none": nn.Identity, "se": SEBlock3D, "eca": ECABlock3D, "cbam": CBAM3D}[kind](*([] if kind == "none" else [ch]))


# ------------------------------------------------------------------ encoder / decoder
class EncoderBlock(nn.Module):
    def __init__(self, in_ch, out_ch, attn="none", conv_type="plain"):
        super().__init__()
        self.conv = DoubleConv3D(in_ch, out_ch, conv_type)
        self.attn = make_attention(attn, out_ch)
        self.pool = nn.MaxPool3d(2, 2)

    def forward(self, x):
        skip = self.attn(self.conv(x))
        return self.pool(skip), skip


class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, conv_type="plain"):
        super().__init__()
        self.conv = DoubleConv3D(in_ch + skip_ch, out_ch, conv_type)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class SAGEUNet(nn.Module):
    def __init__(self, in_channels=4, num_classes=4, widths=(32, 64, 128, 256), dec_widths=(128, 64, 32, 16),
                 attn="none", conv_type="plain", dilated_bottleneck=False, edge_channels=0, edge_at_inference=False):
        super().__init__()
        self.edge_channels, self.edge_at_inference = edge_channels, edge_at_inference
        w = widths
        self.enc1 = EncoderBlock(in_channels, w[0], attn, conv_type)
        self.enc2 = EncoderBlock(w[0], w[1], attn, conv_type)
        self.enc3 = EncoderBlock(w[1], w[2], attn, conv_type)
        self.enc4 = EncoderBlock(w[2], w[3], attn, conv_type)
        self.bottleneck = DoubleConv3D(w[3], w[3], conv_type, dilation=2 if dilated_bottleneck else 1)
        d = dec_widths
        self.dec4 = DecoderBlock(w[3], w[3], d[0], conv_type)
        self.dec3 = DecoderBlock(d[0], w[2], d[1], conv_type)
        self.dec2 = DecoderBlock(d[1], w[1], d[2], conv_type)
        self.dec1 = DecoderBlock(d[2], w[0], d[3], conv_type)
        self.final_conv = nn.Conv3d(d[3], num_classes, 1)
        self.edge_head = None
        if edge_channels > 0:
            self.edge_head = nn.Sequential(nn.Conv3d(d[3], d[3], 3, padding=1, bias=False), nn.BatchNorm3d(d[3]), ACT(),
                                           nn.Conv3d(d[3], edge_channels, 1))

    @classmethod
    def from_flags(cls, use_se=False, use_ghost=False, dilated_bottleneck=False, use_edge=False,
                   ghost_legacy=False, edge_channels=1, **kw):
        """Convenience constructor with flag-style arguments."""
        return cls(attn="se" if use_se else "none",
                   conv_type=("ghost_legacy" if ghost_legacy else "ghost") if use_ghost else "plain",
                   dilated_bottleneck=dilated_bottleneck, edge_channels=edge_channels if use_edge else 0, **kw)

    def forward(self, x):
        x, s1 = self.enc1(x)
        x, s2 = self.enc2(x)
        x, s3 = self.enc3(x)
        x, s4 = self.enc4(x)
        x = self.bottleneck(x)
        x = self.dec4(x, s4)
        x = self.dec3(x, s3)
        x = self.dec2(x, s2)
        x = self.dec1(x, s1)
        seg = self.final_conv(x)
        edge = self.edge_head(x) if (self.edge_head is not None and (self.training or self.edge_at_inference)) else None
        return seg, edge


# ------------------------------------------------------------------ optional feature capture (figures only)
class FeatureRecorder:
    """with FeatureRecorder(model) as rec: model(x);  rec.features['enc1'] ... (CPU tensors)"""
    NAMES = ["enc1", "enc2", "enc3", "enc4", "bottleneck", "dec4", "dec3", "dec2", "dec1"]

    def __init__(self, model):
        self.model, self.features, self.handles = model, {}, []

    def __enter__(self):
        for n in self.NAMES:
            m = getattr(self.model, n)
            m = m.conv if hasattr(m, "conv") else m
            self.handles.append(m.register_forward_hook(
                lambda mod, i, o, n=n: self.features.__setitem__(n, (o[0] if isinstance(o, tuple) else o).detach().cpu())))
        return self

    def __exit__(self, *a):
        for h in self.handles:
            h.remove()
