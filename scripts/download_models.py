#!/usr/bin/env python3
"""Download the external model files used by ComfyUI-GNMHead and ComfyUI-SAFE-Hair."""

import argparse
import os
import shutil
import sys
import urllib.request
import zipfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FILES = [
    ("gnm/v4_0/gnm_head.npz",
     "https://huggingface.co/google/gnm-v4/resolve/main/v4_0/gnm_head.npz"),
    ("gnm/face_landmarker.task",
     "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"),
    ("gnm/det_10g.onnx",
     "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"),
    ("gnm/mb1_120x120.onnx",
     "https://huggingface.co/Stable-Human/3ddfa_v2/resolve/main/mb1_120x120.onnx"),
    ("safe_hair/safehair_hair20k.pt",
     "https://huggingface.co/WANGAndyYucheng/SAFE-Hair/resolve/main/safehair_hair20k.pt"),
    ("safe_hair/curl/curl_bank.npz",
     "https://huggingface.co/WANGAndyYucheng/SAFE-Hair/resolve/main/curl_bank.npz"),
    ("safe_hair/face_parsing/config.json",
     "https://huggingface.co/jonathandinu/face-parsing/resolve/main/config.json"),
    ("safe_hair/face_parsing/preprocessor_config.json",
     "https://huggingface.co/jonathandinu/face-parsing/resolve/main/preprocessor_config.json"),
    ("safe_hair/face_parsing/model.safetensors",
     "https://huggingface.co/jonathandinu/face-parsing/resolve/main/model.safetensors"),
]

BUNDLED = [
    "gnm/mediapipe_468_gnm.npz",
    "gnm/sparse68_normals.npz",
    "gnm/tddfa_head_v3.npz",
    "safe_hair/usc_template_lm68.npz",
]


def download(url: str, dest: str, force: bool = False) -> None:
    if os.path.isfile(dest) and not force:
        print(f"exists: {dest}")
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    print(f"downloading: {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "ComfyUI-GNMHead-SAFE-Hair/1.0"})
    with urllib.request.urlopen(req, timeout=120) as response, open(tmp, "wb") as out:
        shutil.copyfileobj(response, out, length=1024 * 1024)
    os.replace(tmp, dest)
    print(f"saved: {dest} ({os.path.getsize(dest) / (1024 * 1024):.1f} MB)")


def extract_detector(zip_path: str, dest: str, force: bool = False) -> None:
    if os.path.isfile(dest) and not force:
        print(f"exists: {dest}")
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        member = next((n for n in zf.namelist() if os.path.basename(n) == "det_10g.onnx"), None)
        if member is None:
            raise RuntimeError(f"det_10g.onnx not found in {zip_path}")
        with zf.open(member) as src, open(dest, "wb") as out:
            shutil.copyfileobj(src, out)
    print(f"extracted: {dest}")
    os.remove(zip_path)


def copy_bundled(models_dir: str) -> None:
    for rel in BUNDLED:
        src = os.path.join(REPO_ROOT, "models", rel)
        dst = os.path.join(models_dir, rel)
        if os.path.isfile(src) and not os.path.isfile(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
            print(f"copied: {dst}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", default="models",
                    help="ComfyUI models directory (default: ./models)")
    ap.add_argument("--force", action="store_true", help="re-download existing files")
    args = ap.parse_args()
    models_dir = os.path.abspath(args.models_dir)
    copy_bundled(models_dir)
    for rel, url in FILES:
        dest = os.path.join(models_dir, rel)
        if os.path.isfile(dest) and not args.force:
            print(f"exists: {dest}")
            continue
        if rel == "gnm/det_10g.onnx":
            zip_path = dest + ".zip"
            download(url, zip_path, True)
            extract_detector(zip_path, dest, True)
        else:
            download(url, dest, args.force)
    template = os.path.join(models_dir, "safe_hair", "usc_template.npz")
    if not os.path.isfile(template):
        print()
        print("TODO: usc_template.npz is not redistributable and is not downloaded automatically.")
        print("Build it from the USC-HairSalon head_model.obj following the SAFE-Hair docs:")
        print("  cd custom_nodes/ComfyUI-SAFE-Hair/SAFE-Hair")
        print("  python scripts/build_template.py --head $USC/hairstyles/head_model.obj \\")
        print("      --roots_from $USC/hairstyles --out usc_template.npz")
        print(f"Then copy usc_template.npz to: {template}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
