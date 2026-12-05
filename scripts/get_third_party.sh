#!/bin/bash
# Downloads the official code of two comparison models (not redistributed here):
#   SegFormer3D  (GPL-3.0, github.com/OSUPCVLab/SegFormer3D)
#   MedNeXt      (Apache-2.0, github.com/MIC-DKFZ/MedNeXt; only its three model files)
# Target folder: $SAGE_THIRD_PARTY (default: <repo>/third_party).      Usage:  bash scripts/get_third_party.sh
T=${SAGE_THIRD_PARTY:-"$(cd "$(dirname "$0")/.." && pwd)/third_party"}
mkdir -p "$T" && cd "$T" || exit 1

# ---- SegFormer3D ----
F=SegFormer3D/architectures/segformer3d.py
if [ ! -f $F ]; then
  curl -L -f -s -o sf3d.tgz https://codeload.github.com/OSUPCVLab/SegFormer3D/tar.gz/refs/heads/main \
    && mkdir -p SegFormer3D && tar -xzf sf3d.tgz -C SegFormer3D --strip-components=1 && rm -f sf3d.tgz
fi
[ -f $F ] || { echo "SegFormer3D download failed (put the repository into $T/SegFormer3D)"; exit 1; }
python -c "import einops" 2>/dev/null || pip install einops --no-deps
# PyTorch 2.6 rejects the type annotation of the official TorchScript helper cube_root (round() returns a float there).
# Removing the decorator runs it as plain Python, where round() already returns an int; the computation is unchanged.
sed -i '/^@torch.jit.script$/d' $F
echo "SegFormer3D ready: $T/SegFormer3D   (sha256 of the original download: f5a6a5c2ad4f0e6efd62854f89b3ce92868e262cc2c42af411469c6a68feec2a)"

# ---- MedNeXt (model files only; no package install, no nnU-Net v1) ----
python3 - "$T" <<'PYEOF'
import os, sys, tarfile, urllib.request
T = sys.argv[1]
root = os.path.join(T, "MedNeXt"); pkg = os.path.join(root, "nnunet_mednext", "network_architecture", "mednextv1")
need = ["MedNextV1.py", "blocks.py", "create_mednext_v1.py"]
if all(os.path.exists(os.path.join(pkg, f)) for f in need):
    print("MedNeXt files already present:", pkg); sys.exit(0)
os.makedirs(pkg, exist_ok=True); tgz = os.path.join(T, "mednext.tgz")
urllib.request.urlretrieve("https://codeload.github.com/MIC-DKFZ/MedNeXt/tar.gz/refs/heads/main", tgz)
with tarfile.open(tgz) as t:
    for m in t.getmembers():
        rel = m.name.split("/", 1)[1] if "/" in m.name else ""
        if rel == "LICENSE" or (rel.startswith("nnunet_mednext/network_architecture/mednextv1/") and os.path.basename(rel) in need):
            m.name = rel; t.extract(m, root)
os.remove(tgz)
for d in (os.path.join(root, "nnunet_mednext"), os.path.join(root, "nnunet_mednext", "network_architecture"), pkg):   # empty packages: the originals import all of nnU-Net v1
    open(os.path.join(d, "__init__.py"), "w").close()
print("MedNeXt files ready:", pkg)
PYEOF
