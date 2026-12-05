"""build_model(name, **kw) -> nn.Module with forward(x) -> (seg_logits, edge_logits | None).

SAGE family  : 'sage'  (kwargs: attn, conv_type, dilated_bottleneck, edge_channels, widths, ...)
Baselines    : 'unet3d', 'resunet3d', 'attunet3d'            (original skeleton)
               'unet3d_sage', 'resunet3d_sage', 'attunet3d_sage'   (SAGE skeleton)   + optional edge_channels
MONAI nets   : 'segresnet', 'unetr', 'swinunetr'             (patch size must be divisible by 16 / 16 / 32)
Third party  : 'segformer3d', 'mednext'  official model files downloaded by scripts/get_third_party.sh
nnU-Net      : trained with its own framework -> see nnunet_prepare.py
"""
import torch.nn as nn

from .baselines import BaselineUNet3D
from .sageunet import SAGEUNet


class SegOnly(nn.Module):
    """Wraps a network that returns a single tensor so that it follows the (seg, edge) interface."""

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.edge_channels = 0
        self.edge_at_inference = False

    def forward(self, x):
        return self.net(x), None


def build_model(name, in_channels=4, num_classes=4, patch_size=(96, 96, 96), **kw):
    n = name.lower()
    if n == "sage":
        return SAGEUNet(in_channels, num_classes, **kw)
    if n in ("unet3d", "resunet3d", "attunet3d"):
        return BaselineUNet3D(n.replace("3d", ""), "original", in_channels, num_classes, **kw)
    if n in ("unet3d_sage", "resunet3d_sage", "attunet3d_sage"):
        return BaselineUNet3D(n.replace("3d_sage", ""), "sage", in_channels, num_classes, **kw)
    if n == "segresnet":
        from monai.networks.nets import SegResNet
        return SegOnly(SegResNet(spatial_dims=3, in_channels=in_channels, out_channels=num_classes,
                                 init_filters=kw.get("init_filters", 16), blocks_down=(1, 2, 2, 4),
                                 blocks_up=(1, 1, 1), dropout_prob=kw.get("dropout", 0.0)))
    if n == "unetr":
        from monai.networks.nets import UNETR
        return SegOnly(UNETR(in_channels=in_channels, out_channels=num_classes, img_size=tuple(patch_size),
                             feature_size=kw.get("feature_size", 16), hidden_size=768, mlp_dim=3072, num_heads=12,
                             proj_type="perceptron", norm_name="instance", res_block=True, dropout_rate=0.0))
    if n == "swinunetr":
        from monai.networks.nets import SwinUNETR
        try:
            net = SwinUNETR(in_channels=in_channels, out_channels=num_classes, feature_size=kw.get("feature_size", 48),
                            use_checkpoint=kw.get("use_checkpoint", True), spatial_dims=3)
        except TypeError:                                   # older MONAI needs img_size
            net = SwinUNETR(img_size=tuple(patch_size), in_channels=in_channels, out_channels=num_classes,
                            feature_size=kw.get("feature_size", 48), use_checkpoint=kw.get("use_checkpoint", True))
        return SegOnly(net)
    if n == "mednext":                                        # official model files, see scripts/get_third_party.sh
        from .external import build_mednext
        return SegOnly(build_mednext(in_channels=in_channels, num_classes=num_classes, **kw))
    if n == "segformer3d":                                    # official code, see scripts/get_third_party.sh
        from .external import build_segformer3d
        return SegOnly(build_segformer3d(in_channels=in_channels, num_classes=num_classes, **kw))
    raise ValueError(f"unknown model '{name}'")
