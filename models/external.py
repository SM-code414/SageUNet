"""Third-party models whose official code is downloaded at run time by scripts/get_third_party.sh (not redistributed here)."""
import importlib.util
import os

THIRD = os.environ.get("SAGE_THIRD_PARTY", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party"))


def build_segformer3d(in_channels=4, num_classes=4, **kw):
    """SegFormer3D (Perera et al., CVPR Workshops 2024), official implementation, loaded from its file path."""
    f = os.path.join(THIRD, "SegFormer3D", "architectures", "segformer3d.py")
    if not os.path.exists(f):
        raise FileNotFoundError(f"{f} not found - run scripts/get_third_party.sh first")
    spec = importlib.util.spec_from_file_location("segformer3d_official", f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.SegFormer3D(in_channels=in_channels, num_classes=num_classes, **kw)


def build_mednext(in_channels=4, num_classes=4, model_id="S", kernel_size=3, **kw):
    """MedNeXt (Roy et al., MICCAI 2023), official model files only (they need nothing but torch).  See scripts/get_third_party.sh."""
    import sys
    root = os.path.join(THIRD, "MedNeXt")
    if not os.path.exists(os.path.join(root, "nnunet_mednext", "network_architecture", "mednextv1", "MedNextV1.py")):
        raise FileNotFoundError(f"MedNeXt files not found under {root} - run scripts/get_third_party.sh first")
    if root not in sys.path:
        sys.path.insert(0, root)
    from nnunet_mednext.network_architecture.mednextv1.create_mednext_v1 import create_mednext_v1
    return create_mednext_v1(num_input_channels=in_channels, num_classes=num_classes, model_id=model_id, kernel_size=kernel_size, deep_supervision=False)
