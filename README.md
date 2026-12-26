# ComfyUI GNM Head + SAFE-Hair

Custom ComfyUI nodes for generating a GNM parametric head from a photo and reconstructing exportable 3D hair strands with SAFE-Hair, including multi-view (front / side profile) fitting and mesh export.

## Contents

- `custom_nodes/ComfyUI-GNMHead` — GNM Head nodes:
  - `GNM Head Load`, `GNM Identity Sample`, `GNM Expression Sample`, `GNM Head Generate`;
  - `GNM Head Fit Image` — MediaPipe 468 landmarks for front/3-4 views, 3DDFA 68-landmark fallback for side profile; shared identity, per-view pose/camera, expression from the front image;
  - `Combine Meshes (MESH)` — aligns GNM head (mm) into the SAFE-Hair template space and merges hair.
- `custom_nodes/ComfyUI-SAFE-Hair` — SAFE-Hair wrapper (`safehair_nodes.py`) with:
  - strand density controls (`min_occupancy`, `mesh_strands`, `mesh_points`);
  - full-length strand resampling for MESH/GLB output;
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

Required model files (not included in this repository):

- `models/gnm/v4_0/gnm_head.npz` — GNM Head v4.0 model;
- `models/gnm/face_landmarker.task` — MediaPipe FaceLandmarker;
- `models/gnm/det_10g.onnx` — InsightFace SCRFD detector;
- `models/gnm/mb1_120x120.onnx` — 3DDFA_V2 MB1 landmark regressor;
- `models/safe_hair/safehair_hair20k.pt`, `curl_bank.npz`, `usc_template.npz`, `usc_template_landmarks.npz` — SAFE-Hair checkpoint, curl bank and template files.

## Workflows

Open the JSON files from `workflows/` in ComfyUI (or copy them to `user/default/workflows/`).

- Single-view: upload a frontal portrait into `Load Image`.
- Multi-view: upload frontal, side profile and back photos; the back view is skipped while no face is detected, front and profile are used for GNM identity and multi-view hair merge.

Output: `output/3d/head_with_hair_*.glb` (head + hair mesh) and `output/safehair_*.obj` (full-resolution strands).
