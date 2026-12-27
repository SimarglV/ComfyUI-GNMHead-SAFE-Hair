# ComfyUI GNM Head + SAFE-Hair

Custom ComfyUI nodes for generating a GNM parametric head from a photo and reconstructing exportable 3D hair strands with SAFE-Hair, including multi-view (front / side profile) fitting and mesh export.

## Contents

- `custom_nodes/ComfyUI-GNMHead` — GNM Head nodes:
  - `GNM Head Load`, `GNM Identity Sample`, `GNM Expression Sample`, `GNM Head Generate`;
  - `GNM Head Fit Image` — MediaPipe 468 landmarks for front/3-4 views, 3DDFA 68-landmark fallback for side profile; shared identity, per-view pose/camera, expression from the front image;
  - `GNM Blend Shape Studio` — real-time interactive 3D preview with GNM expression blend shapes; optional `hair` / `brows` / `lashes` inputs are shown in the preview; saves GLB with glTF morph targets (Blender Shape Keys) and separate `GNM_Head` / `SAFE_Hair` / `GNM_Brows` / `GNM_Lashes` objects (`hair_mesh` output exposes the attached hair for Alembic);
  - `GNM Generate Brows & Lashes` — procedural brow and upper-eyelash strand meshes from GNM brow/eye landmarks and head surface, in the SAFE-Hair template mm space;
  - `Combine Meshes (MESH)` — aligns GNM head (mm) into the SAFE-Hair template space and merges hair.
- `custom_nodes/ComfyUI-SAFE-Hair` — SAFE-Hair wrapper (`safehair_nodes.py`) with:
  - strand density controls (`min_occupancy`, `mesh_strands`, `mesh_points`);
  - full-length strand resampling for MESH/GLB output and a `guides` strand output;
  - `SAFE-Hair Save Alembic (ABC)` — writes hair and optional guide/brow/lash layer MESHes as separate Alembic Curves objects (`SAFE_Hair`, `SAFE_Hair_guides`, `GNM_Brows`, `GNM_Lashes`) via headless Blender;
  - experimental multi-view strand merge in canonical scalp space;
  - profile camera fallback (SCRFD + 3DDFA + face-mask filtering) in `SAFE-Hair/safe_hair/wild.py`.
- `workflows/`:
  - `head_with_hair_from_photo.json` — single portrait workflow;
  - `head_with_hair_multiview_from_photos.json` — front/side/back workflow.
- `models/` — small mapping/helper tables used by the nodes (not model weights).

## Installation

Copy `custom_nodes/ComfyUI-GNMHead` and `custom_nodes/ComfyUI-SAFE-Hair` into your ComfyUI `custom_nodes/` directory, and copy `models/` files into your ComfyUI `models/` directory.

Install dependencies into the ComfyUI Python environment:

```bash
pip install -r custom_nodes/ComfyUI-SAFE-Hair/requirements.txt
pip install onnxruntime
# Google GNM library (github.com/google/gnm), editable install:
pip install -e /path/to/gnm
```

## Downloading models

Large model weights are not stored in this repository. Download them with the helper script (standard Python 3, no extra packages):

```bash
python scripts/download_models.py --models-dir /path/to/ComfyUI/models
```

The script downloads into the ComfyUI `models/` directory:

| File | Source |
| :--- | :--- |
| `gnm/v4_0/gnm_head.npz` | https://huggingface.co/google/gnm-v4/resolve/main/v4_0/gnm_head.npz |
| `gnm/face_landmarker.task` | https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task |
| `gnm/det_10g.onnx` | https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip (`det_10g.onnx` from the archive) |
| `gnm/mb1_120x120.onnx` | https://huggingface.co/Stable-Human/3ddfa_v2/resolve/main/mb1_120x120.onnx |
| `safe_hair/safehair_hair20k.pt` | https://huggingface.co/WANGAndyYucheng/SAFE-Hair/resolve/main/safehair_hair20k.pt |
| `safe_hair/curl/curl_bank.npz` | https://huggingface.co/WANGAndyYucheng/SAFE-Hair/resolve/main/curl_bank.npz |
| `safe_hair/face_parsing/{config.json,preprocessor_config.json,model.safetensors}` | https://huggingface.co/jonathandinu/face-parsing |

It also copies the small bundled mapping files from `models/` (`mediapipe_468_gnm.npz`, `sparse68_normals.npz`, `tddfa_head_v3.npz`, `usc_template_lm68.npz`).

### SAFE-Hair template

`usc_template.npz` is derived from the non-redistributable USC-HairSalon `head_model.obj` and is not downloaded automatically. Build it once following the SAFE-Hair instructions:

```bash
cd custom_nodes/ComfyUI-SAFE-Hair/SAFE-Hair
python scripts/build_template.py \
  --head $USC/hairstyles/head_model.obj \
  --roots_from $USC/hairstyles \
  --out usc_template.npz
```

Copy `usc_template.npz` to `models/safe_hair/usc_template.npz`. `usc_template_landmarks.npz` is generated automatically on first run if missing.

Manual alternative (Hugging Face CLI):

```bash
hf download google/gnm-v4 v4_0/gnm_head.npz --local-dir models/gnm
hf download WANGAndyYucheng/SAFE-Hair safehair_hair20k.pt curl_bank.npz --local-dir models/safe_hair
curl -L -o models/gnm/mb1_120x120.onnx https://huggingface.co/Stable-Human/3ddfa_v2/resolve/main/mb1_120x120.onnx
curl -L -o models/gnm/face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
# buffalo_l.zip -> extract det_10g.onnx to models/gnm/det_10g.onnx
```

## Workflows

Open the JSON files from `workflows/` in ComfyUI (or copy them to `user/default/workflows/`).

- Single-view: upload a frontal portrait into `Load Image`.
- Multi-view: upload frontal, side profile and back photos; the back view is skipped while no face is detected, front and profile are used for GNM identity and multi-view hair merge.

Output: `output/3d/head_with_hair_*.glb` (head + hair mesh), `output/3d/head_with_hair_*.abc` (hair, guides, brows and lashes curves for Alembic/game groom pipelines) and `output/safehair_*.obj` (full-resolution strands).

### Alembic hair export

`SAFE-Hair Save Alembic (ABC)` converts the SAFE-Hair strand tube MESH (directly from `SAFE-Hair Reconstruct`, `Attach Hair To Head`, or the `hair_mesh` output of `GNM Blend Shape Studio`) and optional `guides` / `brows` / `lashes` MESH inputs into a `.abc` with separate Curves objects (`SAFE_Hair`, `SAFE_Hair_guides`, `GNM_Brows`, `GNM_Lashes`; `position` + per-point `radius`). It needs Blender 4.3+ installed locally; the exporter runs headless and looks for `blender` in `blender_path`, `BLENDER_PATH`, `PATH`, then standard install folders.

- `mesh_strands` / `mesh_points` in `SAFE-Hair Reconstruct` control the exported hair/guide strand count and points per strand.
- `guides` output of `SAFE-Hair Reconstruct` is a subset of guide strands; attach it with `Attach Hair To Head` before connecting to the exporter.
- `brows` / `lashes` outputs of `GNM Generate Brows & Lashes` are generated procedurally from GNM landmarks (same base identity/expression and SAFE-Hair alignment as the studio); strand counts and lengths are adjustable.
- `scale`: `0.001` for meters (default, matches the GLB), `0.1` for centimeters (matches the game `.hair.abc` reference scale), `1.0` for millimeters.
- `up_axis`: `Y-up` (default) writes standard Y-up Alembic — Blender's Alembic importer brings it upright and aligned with the GLB; `Z-up` writes raw Z-up coordinates like the attached game `.hair.abc` for engines that read Z-up grooms directly.
- `radius_mm` controls hair curves and `detail_radius_mm` controls guide/brow/lash curves (default `0.05` mm).
