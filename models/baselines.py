"""UNet3D / ResUNet3D / AG-UNet3D baselines with one interface: forward() -> (seg_logits, edge_logits | None).

skeleton='original' : widths 32-64-128-256, bottleneck 512, ConvTranspose3d up-sampling, ReLU
                      (22.58 M / 22.93 M / 22.67 M parameters).
skeleton='sage'     : the SAGE-UNet skeleton (bottleneck 256, decoder 128-64-32-16, trilinear up-sampling, GELU).
                      A 'unet' at this skeleton is identical to SAGEUNet with every flag off, so
                      'resunet' / 'attunet' at this skeleton isolate the effect of the block type
                      from the effect of the width / decoder reduction.
edge_channels > 0   : attaches the same auxiliary boundary head used by SAGE-UNet (training only), so the
                      'dual-head' idea can be tested on every backbone.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _act(kind):
    return nn.ReLU(inplace=True) if kind == "relu" else nn.GELU()


class PlainBlock(nn.Module):
    def __init__(self, i, o, act="relu", bias=False):
        super().__init__()
        self.net = nn.Sequential(nn.Conv3d(i, o, 3, padding=1, bias=bias), nn.BatchNorm3d(o), _act(act),
                                 nn.Conv3d(o, o, 3, padding=1, bias=bias), nn.BatchNorm3d(o), _act(act))

    def forward(self, x):
        return self.net(x)


class ResBlock(nn.Module):
    def __init__(self, i, o, act="relu", bias=False):
        super().__init__()
        self.c1, self.b1 = nn.Conv3d(i, o, 3, padding=1, bias=False), nn.BatchNorm3d(o)
        self.c2, self.b2 = nn.Conv3d(o, o, 3, padding=1, bias=False), nn.BatchNorm3d(o)
        self.short = nn.Conv3d(i, o, 1) if i != o else nn.Identity()
        self.act = _act(act)

    def forward(self, x):
        y = self.act(self.b1(self.c1(x)))
        y = self.b2(self.c2(y)) + self.short(x)
        return self.act(y)


class AttentionGate3D(nn.Module):
    def __init__(self, f_g, f_l, f_int):
        super().__init__()
        self.wg = nn.Sequential(nn.Conv3d(f_g, f_int, 1, bias=False), nn.BatchNorm3d(f_int))
        self.wx = nn.Sequential(nn.Conv3d(f_l, f_int, 1, bias=False), nn.BatchNorm3d(f_int))
        self.psi = nn.Sequential(nn.Conv3d(f_int, 1, 1, bias=False), nn.BatchNorm3d(1), nn.Sigmoid())

    def forward(self, g, x):
        return x * self.psi(F.relu(self.wg(g) + self.wx(x), inplace=True))


class BaselineUNet3D(nn.Module):
    def __init__(self, variant="unet", skeleton="original", in_channels=4, num_classes=4, edge_channels=0,
                 edge_at_inference=False):
        super().__init__()
        assert variant in ("unet", "resunet", "attunet") and skeleton in ("original", "sage")
        self.variant, self.skeleton = variant, skeleton
        self.edge_channels, self.edge_at_inference = edge_channels, edge_at_inference
        w = (32, 64, 128, 256)
        if skeleton == "original":
            bott, dec, act, self.up_mode = 512, (256, 128, 64, 32), "relu", "transpose"
        else:
            bott, dec, act, self.up_mode = 256, (128, 64, 32, 16), "gelu", "trilinear"
        bias = variant == "attunet"                       # the attention-gate variant uses conv biases
        Blk = ResBlock if variant == "resunet" else PlainBlock
        mk = lambda i, o: Blk(i, o, act, bias) if Blk is PlainBlock else Blk(i, o, act)
        self.pool = nn.MaxPool3d(2)
        self.enc = nn.ModuleList([mk(in_channels, w[0]), mk(w[0], w[1]), mk(w[1], w[2]), mk(w[2], w[3])])
        self.bott = mk(w[3], bott)
        prev = [bott, dec[0], dec[1], dec[2]]
        skips = [w[3], w[2], w[1], w[0]]
        if self.up_mode == "transpose":
            self.up = nn.ModuleList([nn.ConvTranspose3d(prev[k], dec[k], 2, stride=2) for k in range(4)])
            up_out = list(dec)
        else:
            self.up = None
            up_out = prev
        self.dec = nn.ModuleList([mk(up_out[k] + skips[k], dec[k]) for k in range(4)])
        self.gates = None
        if variant == "attunet":                          # gates on the three deepest skips
            self.gates = nn.ModuleList([AttentionGate3D(up_out[k], skips[k], skips[k] // 2) for k in range(3)])
        self.outc = nn.Conv3d(dec[3], num_classes, 1)
        self.edge_head = None
        if edge_channels > 0:
            self.edge_head = nn.Sequential(nn.Conv3d(dec[3], dec[3], 3, padding=1, bias=False), nn.BatchNorm3d(dec[3]),
                                           _act(act), nn.Conv3d(dec[3], edge_channels, 1))

    def forward(self, x):
        s1 = self.enc[0](x)
        s2 = self.enc[1](self.pool(s1))
        s3 = self.enc[2](self.pool(s2))
        s4 = self.enc[3](self.pool(s3))
        x = self.bott(self.pool(s4))
        for k, skip in enumerate((s4, s3, s2, s1)):
            x = self.up[k](x) if self.up is not None else F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
            if self.gates is not None and k < 3:
                skip = self.gates[k](x, skip)
            x = self.dec[k](torch.cat([x, skip], dim=1))
        seg = self.outc(x)
        edge = self.edge_head(x) if (self.edge_head is not None and (self.training or self.edge_at_inference)) else None
        return seg, edge
