"""ComfyUI nodes for Google GNM Head (parametric human head model).

Pipeline: GNM Head Load (models/gnm/*.npz) -> optional GNM Expression/Identity
Sample -> GNM Head Generate (MESH for the mesh-processing nodes).
"""

from __future__ import annotations

import json
import logging
import math
import os
import struct

import cv2
import mediapipe as mp
import numpy as np
import onnxruntime as ort
import torch
import trimesh
from PIL import Image
from mediapipe.tasks import python as mppt
from mediapipe.tasks.python import vision

import folder_paths
import comfy.model_management
from comfy_api.latest import io, ui

from gnm.shape import gnm_common, gnm_landmarks, gnm_numpy, gnm_pytorch, semantic_sampler

CATEGORY = "GNM Head"

GNM_HEAD = io.Custom("GNM_HEAD")
GNM_PARAMS = io.Custom("GNM_PARAMS")

GNM_DIR = os.path.join(folder_paths.models_dir, "gnm")
folder_paths.add_model_folder_path("gnm", GNM_DIR)
FACE_LANDMARKER_PATH = os.path.join(GNM_DIR, "face_landmarker.task")
DENSE_LANDMARK_FILE = os.path.join(GNM_DIR, "mediapipe_468_gnm.npz")
SCRFD_ONNX_PATH = os.path.join(GNM_DIR, "det_10g.onnx")
TDDFA_ONNX_PATH = os.path.join(GNM_DIR, "mb1_120x120.onnx")
TDDFA_BASE_PATH = os.path.join(GNM_DIR, "tddfa_head_v3.npz")
SPARSE68_NORMALS_PATH = os.path.join(GNM_DIR, "sparse68_normals.npz")
FACE_PARSER_DIR = os.path.join(folder_paths.models_dir, "safe_hair", "face_parsing")
_FACE_LABELS = (1, 2, 3, 4, 5, 6, 7, 10, 11, 12)
_SILHOUETTE_WEIGHT = 0.35

# MediaPipe FaceMesh landmarks corresponding to the 68 GNM sparse landmarks (iBUG order).
_MEDIAPIPE_68 = [
    127, 93, 132, 58, 172, 136, 150, 176, 175, 400, 379, 365, 397, 288, 361, 323, 356,
    70, 63, 105, 66, 107,
    336, 296, 334, 293, 300,
    168, 197, 195, 4,
    98, 240, 2, 460, 327,
    33, 160, 158, 133, 153, 144,
    362, 385, 387, 263, 373, 380,
    61, 74, 72, 11, 302, 270, 291, 321, 405, 17, 181, 91,
    61, 41, 12, 271, 291, 403, 15, 179,
]
_MEDIAPIPE_68_WEIGHTS = np.array([0.6] * 17 + [0.8] * 10 + [1.0] * 9 + [1.2] * 12 + [1.2] * 20, np.float32)
_MEDIAPIPE_FACE_OVAL = {
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
    152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
}
_MEDIAPIPE_468_WEIGHTS = np.array([0.6 if i in _MEDIAPIPE_FACE_OVAL else 1.0 for i in range(468)], np.float32)

# Small model files, kept for the session and keyed by resolved path.
_GNM_CACHE: dict[str, gnm_numpy.GNM] = {}
_EXPRESSION_SAMPLER: semantic_sampler.ExpressionSampler | None = None
_IDENTITY_SAMPLER: semantic_sampler.IdentitySampler | None = None


_GNM_HELPER_FILES = {"mediapipe_468_gnm.npz", "sparse68_normals.npz", "tddfa_head_v3.npz"}


def _gnm_model_options() -> list[str]:
    options = []
    for name in folder_paths.get_filename_list("gnm"):
        norm = name.replace("\\", "/")
        if norm.lower().endswith(".npz") and os.path.basename(norm).lower() not in _GNM_HELPER_FILES:
            for option in (name, norm):
                if option not in options:
                    options.append(option)
    return options


def _load_gnm(model_file: str) -> gnm_numpy.GNM:
    path = folder_paths.get_full_path("gnm", model_file.replace("\\", "/"))
    if path is None:
        raise FileNotFoundError(f"GNM model file not found in models/gnm: {model_file}")
    cached = _GNM_CACHE.get(path)
    if cached is None:
        cached = gnm_numpy.GNM.from_custom_file(path)
        _GNM_CACHE[path] = cached
    return cached


def _expression_sampler() -> semantic_sampler.ExpressionSampler:
    global _EXPRESSION_SAMPLER
    if _EXPRESSION_SAMPLER is None:
        _EXPRESSION_SAMPLER = semantic_sampler.ExpressionSampler()
    return _EXPRESSION_SAMPLER


def _identity_sampler() -> semantic_sampler.IdentitySampler:
    global _IDENTITY_SAMPLER
    if _IDENTITY_SAMPLER is None:
        _IDENTITY_SAMPLER = semantic_sampler.IdentitySampler()
    return _IDENTITY_SAMPLER


def _detect_face_points(image: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    img = (image[0].clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
    h, w = img.shape[:2]
    options = vision.FaceLandmarkerOptions(
        base_options=mppt.BaseOptions(model_asset_path=FACE_LANDMARKER_PATH),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
    )
    detector = vision.FaceLandmarker.create_from_options(options)
    try:
        result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img)))
    finally:
        detector.close()
    if not result.face_landmarks:
        raise ValueError("GNM Head Fit Image: no face detected in the image")
    points = np.array([[p.x * w, p.y * h] for p in result.face_landmarks[0]], np.float32)
    return points, img


def _scrfd_detect(img: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, float]]:
    sess = ort.InferenceSession(SCRFD_ONNX_PATH, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    output_names = [o.name for o in sess.get_outputs()]
    size = (640, 640)
    blob = cv2.dnn.blobFromImage(img, 1.0 / 128, size, (127.5, 127.5, 127.5), swapRB=False)
    outs = sess.run(output_names, {input_name: blob})
    scores_list, bboxes_list, kpss_list = [], [], []
    for idx, stride in enumerate((8, 16, 32)):
        scores = outs[idx].reshape(-1)
        bbox_preds = outs[idx + 3].reshape(-1, 4) * stride
        kps_preds = outs[idx + 6].reshape(-1, 10) * stride
        height, width = size[1] // stride, size[0] // stride
        anchors = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32)
        anchors = np.stack([(anchors * stride).reshape((-1, 2))] * 2, axis=1).reshape((-1, 2))
        pos = np.where(scores >= 0.5)[0]
        if len(pos) == 0:
            continue
        scores_list.append(scores[pos])
        bboxes_list.append(_distance2bbox(anchors, bbox_preds)[pos])
        kpss_list.append(_distance2kps(anchors, kps_preds)[pos])
    if not scores_list:
        return []
    scores = np.concatenate(scores_list).reshape(-1)
    bboxes = np.vstack(bboxes_list)
    kpss = np.vstack(kpss_list)
    scale = np.array([img.shape[1] / size[0], img.shape[0] / size[1]], np.float32)
    dets = []
    for i in scores.argsort()[::-1]:
        bbox = (bboxes[i].reshape(2, 2) * scale).reshape(-1)
        kps = kpss[i].reshape(5, 2) * scale
        score = float(scores[i])
        if all(_iou(bbox, d[0]) <= 0.4 for d in dets):
            dets.append((bbox, kps, score))
    return dets


def _distance2bbox(points, distance):
    return np.stack([
        points[:, 0] - distance[:, 0], points[:, 1] - distance[:, 1],
        points[:, 0] + distance[:, 2], points[:, 1] + distance[:, 3],
    ], axis=-1)


def _distance2kps(points, distance):
    preds = []
    for i in range(0, distance.shape[1], 2):
        preds.append(points[:, i % 2] + distance[:, i])
        preds.append(points[:, i % 2 + 1] + distance[:, i + 1])
    return np.stack(preds, axis=-1)


def _iou(a, b):
    xx1, yy1 = max(a[0], b[0]), max(a[1], b[1])
    xx2, yy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-6)


def _tddfa_68(img: np.ndarray) -> np.ndarray | None:
    if not (os.path.isfile(SCRFD_ONNX_PATH) and os.path.isfile(TDDFA_ONNX_PATH) and os.path.isfile(TDDFA_BASE_PATH)):
        return None
    dets = _scrfd_detect(img)
    if not dets:
        return None
    left, top, right, bottom = dets[0][0]
    old_size = (right - left + bottom - top) / 2
    cx = right - (right - left) / 2.0
    cy = bottom - (bottom - top) / 2.0 + old_size * 0.14
    size = int(old_size * 1.58)
    roi = [cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2]
    sx, sy, ex, ey = [int(round(v)) for v in roi]
    dh, dw = ey - sy, ex - sx
    crop = np.zeros((dh, dw, 3), np.uint8)
    sx0, sy0, ex0, ey0 = max(0, sx), max(0, sy), min(img.shape[1], ex), min(img.shape[0], ey)
    dsx, dsy = sx0 - sx, sy0 - sy
    crop[dsy:dsy + (ey0 - sy0), dsx:dsx + (ex0 - sx0)] = img[sy0:ey0, sx0:ex0, ::-1]
    crop = cv2.resize(crop, (120, 120), interpolation=cv2.INTER_LINEAR)
    inp = (crop.astype(np.float32).transpose(2, 0, 1)[None] - 127.5) / 128.0
    sess = ort.InferenceSession(TDDFA_ONNX_PATH, providers=["CPUExecutionProvider"])
    out = sess.run(None, {sess.get_inputs()[0].name: inp})[0].flatten()
    base = np.load(TDDFA_BASE_PATH)
    param = out * base["std"] + base["mean"]
    R_ = param[:12].reshape(3, 4)
    R, offset = R_[:, :3], R_[:, 3:4]
    shp = param[12:52].reshape(-1, 1)
    exp = param[52:].reshape(-1, 1)
    pts = R @ (base["u_base"] + base["w_shp_base"] @ shp + base["w_exp_base"] @ exp).reshape(3, -1, order="F") + offset
    pts[0] -= 1
    pts[2] -= 1
    pts[1] = 120 - pts[1]
    scale_x, scale_y = (ex - sx) / 120, (ey - sy) / 120
    pts[0] = pts[0] * scale_x + sx
    pts[1] = pts[1] * scale_y + sy
    return np.stack([pts[0], pts[1]], axis=1).astype(np.float32)


def _detect_view_points(image: torch.Tensor) -> tuple[np.ndarray, np.ndarray, str]:
    mp_error = None
    if os.path.isfile(FACE_LANDMARKER_PATH):
        try:
            points, img = _detect_face_points(image)
            return points, img, "mediapipe"
        except (ValueError, RuntimeError, OSError) as e:
            mp_error = e
    else:
        mp_error = FileNotFoundError(f"MediaPipe face landmarker not found: {FACE_LANDMARKER_PATH}")
    img = (image[0].clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
    points = _tddfa_68(img)
    if points is None:
        raise mp_error
    return points, img, "tddfa"


def _landmark_data(gnm: gnm_numpy.GNM, kind: str, dense: bool):
    normals = None
    if kind == "tddfa":
        config = gnm_landmarks.load_landmarks(gnm_landmarks.GNMLandmarksType.HEAD_SPARSE_68)
        idx, w = config.indices, config.weights.astype(np.float32)
        weights = _MEDIAPIPE_68_WEIGHTS
        if os.path.isfile(SPARSE68_NORMALS_PATH):
            normals = np.load(SPARSE68_NORMALS_PATH)["normals"].astype(np.float32)
    elif dense and os.path.isfile(DENSE_LANDMARK_FILE):
        mapping = np.load(DENSE_LANDMARK_FILE)
        idx = mapping["indices"].astype(np.int32)
        w = mapping["weights"].astype(np.float32)
        weights = _MEDIAPIPE_468_WEIGHTS
    else:
        config = gnm_landmarks.load_landmarks(gnm_landmarks.GNMLandmarksType.HEAD_SPARSE_68)
        idx, w = config.indices, config.weights.astype(np.float32)
        weights = _MEDIAPIPE_68_WEIGHTS
    tpl = np.asarray(gnm.template_vertex_positions, np.float32)
    return dict(
        lm_tpl=(tpl[idx] * w[..., None]).sum(1),
        id_basis=(np.asarray(gnm.vertex_identity_basis, np.float32)[:, idx, :] * w[None, :, :, None]).sum(2),
        expr_basis=(np.asarray(gnm.expression_basis, np.float32)[:, idx, :] * w[None, :, :, None]).sum(2),
        weights=weights,
        normals=normals,
    )


def _load_face_parser():
    if not os.path.isdir(FACE_PARSER_DIR):
        raise FileNotFoundError(f"Face parser not found: {FACE_PARSER_DIR}. Run scripts/download_models.py to download it.")
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
    device = comfy.model_management.get_torch_device()
    proc = SegformerImageProcessor.from_pretrained(FACE_PARSER_DIR, local_files_only=True)
    net = SegformerForSemanticSegmentation.from_pretrained(FACE_PARSER_DIR, local_files_only=True).to(device).eval()
    return proc, net, device


@torch.no_grad()
def _face_mask_points(proc, net, device, img_rgb: np.ndarray, n: int = 800) -> np.ndarray | None:
    x = proc(images=Image.fromarray(img_rgb), return_tensors="pt")["pixel_values"].to(device)
    prob = net(pixel_values=x).logits.softmax(1)[0]
    mask = (prob[list(_FACE_LABELS)].sum(0) > 0.5).cpu().numpy().astype(np.uint8)
    mask = cv2.resize(mask, (img_rgb.shape[1], img_rgb.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None
    take = np.linspace(0, len(ys) - 1, min(n, len(ys))).astype(np.int64)
    return np.stack([xs[take], ys[take]], axis=1).astype(np.float32)


def _silhouette_data(gnm: gnm_numpy.GNM, count: int = 800):
    idx = gnm.vertex_group_indices("hockey_mask")
    idx = idx[np.linspace(0, len(idx) - 1, min(count, len(idx))).astype(np.int64)]
    tpl = np.asarray(gnm.template_vertex_positions, np.float32)[idx]
    id_b = np.asarray(gnm.vertex_identity_basis, np.float32)[:, idx, :]
    expr_b = np.asarray(gnm.expression_basis, np.float32)[:, idx, :]
    return tpl, id_b, expr_b


def _identity_prior_weights(gnm: gnm_numpy.GNM) -> np.ndarray:
    vb = np.asarray(gnm.vertex_identity_basis, np.float32)
    mirror = vb[:, gnm.mirror_indices, :].copy()
    mirror[:, :, 0] *= -1
    anti = np.linalg.norm((vb - mirror) * 0.5, axis=(1, 2))
    total = np.linalg.norm(vb, axis=(1, 2)) + 1e-9
    return (1.0 - 0.75 * anti / total).astype(np.float32)


def _axis_angle_to_matrix(r: torch.Tensor) -> torch.Tensor:
    theta = r.norm() + 1e-12
    k = r / theta
    K = torch.zeros(3, 3, dtype=r.dtype, device=r.device)
    K[0, 1], K[0, 2], K[1, 0], K[1, 2], K[2, 0], K[2, 1] = -k[2], k[1], k[2], -k[0], -k[1], k[0]
    return torch.eye(3, dtype=r.dtype, device=r.device) + torch.sin(theta) * K + (1 - torch.cos(theta)) * (K @ K)


def _fit_gnm_to_landmarks(gnm: gnm_numpy.GNM, view_specs: list[dict], iters: int, fit_expression: bool,
                          expression_strength: float = 1.0):
    device = comfy.model_management.get_torch_device()
    f_n = 1.2
    K = np.array([[f_n, 0, 0], [0, f_n, 0], [0, 0, 1]], np.float64)
    cache = {}
    views = []
    for spec in view_specs:
        key = (spec["kind"], spec["dense"])
        if key not in cache:
            cache[key] = _landmark_data(gnm, spec["kind"], spec["dense"])
        data = cache[key]
        obs = spec["obs"]
        valid = data["weights"] > 0
        obs_mean = obs[valid].mean(0)
        face_scale = float((obs[valid].max(0) - obs[valid].min(0)).max())
        obs_n = (obs - obs_mean) / face_scale
        ok, rvec, tvec = cv2.solvePnP(data["lm_tpl"][valid].astype(np.float64), obs_n[valid].astype(np.float64),
                                      K, None, flags=cv2.SOLVEPNP_EPNP)
        if ok:
            ok, rvec, tvec = cv2.solvePnP(data["lm_tpl"][valid].astype(np.float64), obs_n[valid].astype(np.float64),
                                          K, None, rvec, tvec, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            raise RuntimeError("GNM Head Fit Image: failed to estimate initial head pose")
        views.append(dict(
            lm_tpl_t=torch.tensor(data["lm_tpl"], dtype=torch.float32, device=device),
            id_t=torch.tensor(data["id_basis"], dtype=torch.float32, device=device),
            expr_t=torch.tensor(data["expr_basis"], dtype=torch.float32, device=device),
            weights_t=torch.tensor(data["weights"], dtype=torch.float32, device=device),
            normals_t=(torch.tensor(data["normals"], dtype=torch.float32, device=device)
                       if data["normals"] is not None else None),
            obs_t=torch.tensor(obs_n, dtype=torch.float32, device=device),
            rotvec=torch.tensor(rvec[:, 0], dtype=torch.float32, device=device, requires_grad=True),
            trans=torch.tensor(tvec[:, 0], dtype=torch.float32, device=device, requires_grad=True),
            face_scale=face_scale,
            obs_mean=obs_mean,
            obs_mean_t=torch.tensor(obs_mean, dtype=torch.float32, device=device),
            is_front=spec["is_front"],
            sil_t=(torch.tensor(spec["sil_pts"], dtype=torch.float32, device=device)
                   if spec.get("sil_pts") is not None else None),
        ))

    id_dim = cache[(view_specs[0]["kind"], view_specs[0]["dense"])]["id_basis"].shape[0]
    expr_dim = cache[(view_specs[0]["kind"], view_specs[0]["dense"])]["expr_basis"].shape[0]
    identity = torch.zeros(id_dim, dtype=torch.float32, device=device, requires_grad=True)
    expression = torch.zeros(expr_dim, dtype=torch.float32, device=device, requires_grad=True)
    prior_w = torch.tensor(_identity_prior_weights(gnm), dtype=torch.float32, device=device)
    sil_tpl_np, sil_id_np, sil_expr_np = _silhouette_data(gnm)
    sil_tpl_t = torch.tensor(sil_tpl_np, dtype=torch.float32, device=device)
    sil_id_t = torch.tensor(sil_id_np, dtype=torch.float32, device=device)
    sil_expr_t = torch.tensor(sil_expr_np, dtype=torch.float32, device=device)
    front_views = [v for v in views if v["is_front"]]
    extra_views = [v for v in views if not v["is_front"]]
    pose_params = [p for v in front_views for p in (v["rotvec"], v["trans"])]
    groups = [dict(params=pose_params, lr=0.01), dict(params=[identity], lr=0.03)]
    if fit_expression:
        groups.append(dict(params=[expression], lr=0.02))
    opt = torch.optim.Adam(groups)

    def project(view, identity_t, expression_t=None, with_expression=False):
        landmarks = view["lm_tpl_t"] + torch.einsum("i,ilc->lc", identity_t, view["id_t"])
        if with_expression:
            landmarks = landmarks + torch.einsum("e,elc->lc", expression_t, view["expr_t"])
        R = _axis_angle_to_matrix(view["rotvec"])
        Xc = landmarks @ R.T + view["trans"]
        proj = f_n * Xc[:, :2] / Xc[:, 2].clamp_min(1e-4)[:, None]
        return Xc, R, proj

    def view_loss(view, Xc, R, proj):
        w = view["weights_t"]
        if view["normals_t"] is not None:
            vis = ((view["normals_t"] @ R.T) * (-Xc)).sum(-1) > 0
            w = w * (0.05 + 0.95 * vis.float())
        return (w * (proj - view["obs_t"]).pow(2).sum(-1)).sum() / w.sum().clamp_min(1e-3)

    def silhouette_loss(view, identity_t, expression_t=None, with_expression=False):
        if view["sil_t"] is None:
            return None
        pts = sil_tpl_t + torch.einsum("i,ilc->lc", identity_t, sil_id_t)
        if with_expression:
            pts = pts + torch.einsum("e,elc->lc", expression_t, sil_expr_t)
        R = _axis_angle_to_matrix(view["rotvec"])
        Xc = pts @ R.T + view["trans"]
        proj = f_n * Xc[:, :2] / Xc[:, 2].clamp_min(1e-4)[:, None]
        proj = proj * view["face_scale"] + view["obs_mean_t"]
        d2 = torch.cdist(proj, view["sil_t"]).pow(2)
        chamfer = d2.min(dim=1).values.mean() + d2.min(dim=0).values.mean()
        return _SILHOUETTE_WEIGHT * chamfer / (view["face_scale"] ** 2)

    for _ in range(iters):
        losses = []
        for view in front_views:
            Xc, R, proj = project(view, identity, expression, fit_expression)
            vl = view_loss(view, Xc, R, proj)
            sl = silhouette_loss(view, identity, expression, fit_expression)
            losses.append(vl + sl if sl is not None else vl)
        loss = torch.stack(losses).mean() + 1e-3 * (identity.pow(2) * prior_w).mean()
        if fit_expression:
            loss = loss + 0.03 * expression.pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    if extra_views:
        # Side/profile views only solve their pose/camera; identity and expression come from the front view.
        fixed_identity = identity.detach()
        extra_opt = torch.optim.Adam([p for v in extra_views for p in (v["rotvec"], v["trans"])], lr=0.01)
        for _ in range(iters):
            losses = []
            for view in extra_views:
                Xc, R, proj = project(view, fixed_identity)
                vl = view_loss(view, Xc, R, proj)
                sl = silhouette_loss(view, fixed_identity)
                losses.append(vl + sl if sl is not None else vl)
            loss = torch.stack(losses).mean()
            extra_opt.zero_grad()
            loss.backward()
            extra_opt.step()

    with torch.no_grad():
        final_expression = (expression.detach() * float(expression_strength)
                            if fit_expression else torch.zeros(expr_dim, dtype=torch.float32, device=device))
        proj_list = []
        for view in views:
            identity_t = identity if view["is_front"] else identity.detach()
            use_expression = fit_expression and view["is_front"]
            _, _, proj = project(view, identity_t, final_expression if use_expression else None, use_expression)
            proj_list.append(proj.cpu().numpy() * view["face_scale"] + view["obs_mean"])
    identity_np = identity.detach().cpu().numpy().astype(np.float32)
    expression_np = final_expression.cpu().numpy().astype(np.float32)
    return identity_np, expression_np, proj_list


def _draw_fit_preview(img: np.ndarray, obs: np.ndarray, proj: np.ndarray) -> np.ndarray:
    canvas = img.copy()
    r = max(1, min(img.shape[:2]) // 256)
    for x, y in obs:
        cv2.circle(canvas, (int(round(float(x))), int(round(float(y)))), r + 1, (0, 255, 0), 1)
    for x, y in proj:
        cv2.circle(canvas, (int(round(float(x))), int(round(float(y)))), r, (30, 60, 255), -1)
    return canvas


def _join_previews(canvases: list[np.ndarray]) -> torch.Tensor:
    height = max(c.shape[0] for c in canvases)
    width = sum(c.shape[1] for c in canvases)
    out = np.zeros((height, width, 3), np.uint8)
    x = 0
    for canvas in canvases:
        out[:canvas.shape[0], x:x + canvas.shape[1]] = canvas
        x += canvas.shape[1]
    return torch.from_numpy(out).float().unsqueeze(0) / 255.0


_BLEND_SHAPES = [
    ("eyes_close", "SQUINT"),
    ("wink_left", "WINK_LEFT"),
    ("wink_right", "WINK_RIGHT"),
    ("mouth_open", "SURPRISE"),
    ("smile", "SMILE_WIDE"),
    ("pucker", "PUCKER"),
    ("snarl", "SNARL"),
]
_BLEND_TARGET_CACHE = {}


class _ZeroLatentRng:
    @staticmethod
    def normal(size):
        return np.zeros(size, dtype=np.float32)


def _blend_target_vectors() -> list[np.ndarray]:
    if not _BLEND_TARGET_CACHE:
        sampler = _expression_sampler()
        for _, label in _BLEND_SHAPES:
            vec = sampler.sample_expression(
                semantic_sampler.Expression[label], num_samples=1, rng=_ZeroLatentRng()
            )[0]
            _BLEND_TARGET_CACHE[label] = np.asarray(vec, np.float32)
    return [_BLEND_TARGET_CACHE[label] for _, label in _BLEND_SHAPES]


def _rot_matrix_deg(rx: float, ry: float, rz: float) -> np.ndarray:
    x, y, z = (math.radians(v) for v in (rx, ry, rz))
    Rx = np.array([[1, 0, 0], [0, math.cos(x), -math.sin(x)], [0, math.sin(x), math.cos(x)]], np.float32)
    Ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]], np.float32)
    Rz = np.array([[math.cos(z), -math.sin(z), 0], [math.sin(z), math.cos(z), 0], [0, 0, 1]], np.float32)
    return Rz @ Ry @ Rx


_SAFE_HAIR_ROT = _rot_matrix_deg(4.37, -0.95, -0.36)
_SAFE_HAIR_SCALE = 1217.2
_SAFE_HAIR_TRANS = np.array([-1.4, -326.0, -72.2], np.float32)


def _to_safe_hair_space(points: np.ndarray) -> np.ndarray:
    return (np.asarray(points, np.float32) @ _SAFE_HAIR_ROT.T) * _SAFE_HAIR_SCALE + _SAFE_HAIR_TRANS


def _vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    tri = vertices[faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]).astype(np.float64)
    out = np.zeros_like(vertices, dtype=np.float64)
    flat = faces.reshape(-1)
    for k in range(3):
        out[:, k] = np.bincount(flat, weights=np.repeat(fn[:, k], 3), minlength=vertices.shape[0])
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
    return out.astype(np.float32)


def _write_blendshape_glb(path: str, objects: list[dict]) -> None:
    bin_parts, views, accessors = [], [], []
    offset = 0

    def add_accessor(arr, type_, comp, target=None, minmax=False, normalized=False):
        nonlocal offset
        data = np.ascontiguousarray(arr).tobytes()
        pad = (-len(data)) % 4
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(data), **({"target": target} if target else {})})
        bin_parts.append(data + b"\x00" * pad)
        offset += len(data) + pad
        acc = {"bufferView": len(views) - 1, "componentType": comp,
               "count": int(arr.shape[0]) if arr.ndim > 1 else int(arr.size),
               "type": type_, **({"normalized": True} if normalized else {})}
        if minmax:
            acc["min"] = arr.min(0).astype(float).tolist()
            acc["max"] = arr.max(0).astype(float).tolist()
        accessors.append(acc)
        return len(accessors) - 1

    nodes, meshes, materials = [], [], []
    mat_index = {}
    for obj in objects:
        mat_name = obj.get("material", "GNM_BlendShape")
        if mat_name not in mat_index:
            mat_index[mat_name] = len(materials)
            materials.append({
                "name": mat_name,
                "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.0, "roughnessFactor": 0.75},
                "doubleSided": True,
            })
        pos_acc = add_accessor(obj["positions"].astype(np.float32), "VEC3", 5126, target=34962, minmax=True)
        nrm_acc = add_accessor(obj["normals"].astype(np.float32), "VEC3", 5126, target=34962)
        col_acc = add_accessor(obj["colors"].astype(np.float32), "VEC4", 5126, target=34962)
        idx_acc = add_accessor(obj["faces"].astype(np.uint32).reshape(-1), "SCALAR", 5125, target=34963)
        prim = {
            "attributes": {"POSITION": pos_acc, "NORMAL": nrm_acc, "COLOR_0": col_acc},
            "indices": idx_acc, "material": mat_index[mat_name], "mode": 4,
        }
        mesh_def = {"name": obj["name"], "primitives": [prim]}
        if obj.get("morph_targets"):
            targets = []
            for target in obj["morph_targets"]:
                target_def = {"POSITION": add_accessor(target["positions"].astype(np.float32), "VEC3", 5126, target=34962, minmax=True)}
                if target.get("normals") is not None:
                    target_def["NORMAL"] = add_accessor(target["normals"].astype(np.float32), "VEC3", 5126, target=34962)
                targets.append(target_def)
            prim["targets"] = targets
            mesh_def["weights"] = [float(w) for w in obj.get("weights", [])]
            mesh_def["extras"] = {"targetNames": list(obj.get("target_names", []))}
        mesh_idx = len(meshes)
        meshes.append(mesh_def)
        nodes.append({"mesh": mesh_idx, "name": obj["name"]})

    gltf = {
        "asset": {"version": "2.0", "generator": "ComfyUI-GNMHead"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": offset}],
    }
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_bytes += b" " * ((-len(json_bytes)) % 4)
    bin_bytes = b"".join(bin_parts)
    total = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total))
        f.write(struct.pack("<I4s", len(json_bytes), b"JSON"))
        f.write(json_bytes)
        f.write(struct.pack("<I4s", len(bin_bytes), b"BIN\x00"))
        f.write(bin_bytes)


def _sample_polyline(poly: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
    seg = np.linalg.norm(poly[1:] - poly[:-1], axis=1)
    cum = np.concatenate(([0.0], np.cumsum(seg)))
    target = float(np.clip(t, 0.0, 1.0)) * cum[-1]
    i = int(np.clip(np.searchsorted(cum, target, side="right") - 1, 0, len(seg) - 1))
    alpha = float(np.clip((target - cum[i]) / max(seg[i], 1e-9), 0.0, 1.0))
    pos = poly[i] * (1.0 - alpha) + poly[i + 1] * alpha
    tangent = (poly[i + 1] - poly[i]) / max(seg[i], 1e-9)
    return pos.astype(np.float32), tangent.astype(np.float32)


def _snap_strand_roots(head_mesh: trimesh.Trimesh, roots: np.ndarray):
    closest, _, tri_ids = trimesh.proximity.closest_point(head_mesh, np.asarray(roots, np.float64))
    normals = np.asarray(head_mesh.face_normals[tri_ids], np.float32)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-9
    outward = closest - head_mesh.bounds.mean(0)
    flip = np.einsum("ij,ij->i", normals, outward) < 0.0
    normals[flip] *= -1.0
    return closest.astype(np.float32), normals


def _gnm_strand_tube_mesh(points: np.ndarray | None, colors: np.ndarray | None, radius_mm: float = 0.8):
    if points is None or len(points) == 0:
        return None
    pts = np.asarray(points, np.float32)
    S, T, _ = pts.shape
    d = np.zeros_like(pts)
    if T > 2:
        d[:, 1:-1] = pts[:, 2:] - pts[:, :-2]
    d[:, 0] = pts[:, 1] - pts[:, 0]
    d[:, -1] = pts[:, -1] - pts[:, -2]
    d /= np.linalg.norm(d, axis=-1, keepdims=True) + 1e-9
    ref = np.array([0.0, 1.0, 0.0], np.float32)
    use_y = np.abs(d @ ref) < 0.9
    ref_vec = np.where(use_y[:, :, None], ref[None, None, :], np.array([1.0, 0.0, 0.0], np.float32))
    u = np.cross(d, ref_vec)
    u /= np.linalg.norm(u, axis=-1, keepdims=True) + 1e-9
    v = np.cross(d, u)
    ang = np.array([0.0, 2.0944, 4.1888], np.float32)
    offs = radius_mm * (np.cos(ang)[None, None, :, None] * u[:, :, None, :]
                        + np.sin(ang)[None, None, :, None] * v[:, :, None, :])
    verts = (pts[:, :, None, :] + offs).reshape(S * T * 3, 3)
    s_idx = np.arange(S, dtype=np.int64)[:, None, None] * (T * 3)
    ring = np.arange(T - 1, dtype=np.int64)[None, :, None] * 3
    side = np.arange(3, dtype=np.int64)[None, None, :]
    f0 = s_idx + ring + side
    f1 = s_idx + ring + (side + 1) % 3
    faces = np.stack((f0, f0 + 3, f1 + 3, f0, f1 + 3, f1), axis=-1).reshape(-1, 3)
    if colors is None:
        colors = np.full((S, 3), 0.08, np.float32)
    colors = np.asarray(colors, np.float32).reshape(S, -1)[:, :3]
    vertex_colors = np.repeat(colors, T * 3, axis=0)
    return io.Mesh.Type(
        vertices=torch.from_numpy(np.ascontiguousarray(verts, dtype=np.float32))[None],
        faces=torch.from_numpy(np.ascontiguousarray(faces, dtype=np.int64))[None],
        vertex_colors=torch.from_numpy(np.ascontiguousarray(vertex_colors, dtype=np.float32))[None],
    )


def _generate_brows_lashes(gnm: gnm_numpy.GNM, identity=None, expression=None, seed=0, brow_strands=220,
                           brow_length_mm=7.5, lash_strands=120, lash_length_mm=8.5, radius_mm=0.06):
    id_vec = (np.asarray(identity["identity"], np.float32)
              if identity and identity.get("identity") is not None else np.zeros(gnm.identity_dim, np.float32))
    ex_vec = (np.asarray(expression["expression"], np.float32)
              if expression and expression.get("expression") is not None else np.zeros(gnm.expression_dim, np.float32))
    tpl = np.asarray(gnm.template_vertex_positions, np.float32)
    head_v = _to_safe_hair_space(
        tpl + np.einsum("i,ivc->vc", id_vec, np.asarray(gnm.vertex_identity_basis, np.float32))
        + np.einsum("e,evc->vc", ex_vec, np.asarray(gnm.expression_basis, np.float32)))
    head_f = np.asarray(gnm.triangles, np.int64)
    head_mesh = trimesh.Trimesh(head_v, head_f, process=False)
    lm_data = _landmark_data(gnm, "sparse", False)
    lm_canon = (lm_data["lm_tpl"] + np.einsum("i,ilc->lc", id_vec, lm_data["id_basis"])
                + np.einsum("e,elc->lc", ex_vec, lm_data["expr_basis"]))
    lm = _to_safe_hair_space(lm_canon)
    up = np.array([0.0, 1.0, 0.0], np.float32)
    rng = np.random.default_rng(int(seed))

    brows = None
    if brow_strands > 0:
        guesses, meta = [], []
        for poly in (lm[[21, 20, 19, 18, 17]], lm[[22, 23, 24, 25, 26]]):  # inner -> outer, both sides
            for i in range(int(brow_strands)):
                t = (i + rng.random()) / int(brow_strands)
                center, tangent = _sample_polyline(poly, t)
                up_proj = up - tangent * float(up @ tangent)
                up_proj = up_proj / (np.linalg.norm(up_proj) + 1e-9)
                band = 4.0 * (0.55 + 0.45 * math.sin(math.pi * t))
                guesses.append(center + up_proj * float(rng.uniform(-0.5, 0.5) * band))
                meta.append((t, tangent, up_proj))
        roots, normals = _snap_strand_roots(head_mesh, np.stack(guesses))
        strands = []
        s = np.array([0.0, 0.35, 0.70, 1.0], np.float32)[:, None]
        lift = np.array([0.0, 0.07, 0.13, 0.18], np.float32)[:, None]
        for (t, tangent, up_proj), root, normal in zip(meta, roots, normals):
            flow = tangent * 0.72 + up_proj * (0.45 - 0.30 * t) + normal * 0.22 + rng.normal(0.0, 0.08, 3).astype(np.float32)
            flow /= np.linalg.norm(flow) + 1e-9
            length = brow_length_mm * (0.8 + 0.35 * rng.random()) * (0.8 + 0.25 * math.sin(math.pi * t))
            strands.append(root[None, :] + flow[None, :] * (length * s) + normal[None, :] * (length * lift))
        brows = np.stack(strands).astype(np.float32)

    lashes = None
    if lash_strands > 0:
        guesses, meta = [], []
        for poly in (lm[[39, 38, 37, 36]], lm[[42, 43, 44, 45]]):  # upper eyelid inner -> outer
            for i in range(int(lash_strands)):
                t = (i + rng.random()) / int(lash_strands)
                center, tangent = _sample_polyline(poly, t)
                up_proj = up - tangent * float(up @ tangent)
                up_proj = up_proj / (np.linalg.norm(up_proj) + 1e-9)
                guesses.append(center)
                meta.append((t, tangent, up_proj))
        roots, normals = _snap_strand_roots(head_mesh, np.stack(guesses))
        strands = []
        s = np.array([0.0, 0.22, 0.46, 0.72, 1.0], np.float32)[:, None]
        curl = np.array([0.0, 0.05, 0.16, 0.34, 0.58], np.float32)[:, None]
        for (t, tangent, up_proj), root, normal in zip(meta, roots, normals):
            flow = normal * 0.72 + up_proj * 0.48 + tangent * (0.15 + 0.35 * t) + rng.normal(0.0, 0.05, 3).astype(np.float32)
            flow /= np.linalg.norm(flow) + 1e-9
            length = lash_length_mm * (0.55 + 0.55 * t) * (0.85 + 0.30 * rng.random())
            strands.append(root[None, :] + flow[None, :] * (length * s) + up_proj[None, :] * (length * curl))
        lashes = np.stack(strands).astype(np.float32)

    brows_mesh = _gnm_strand_tube_mesh(
        brows, np.tile(np.array([0.10, 0.065, 0.04], np.float32), (len(brows), 1)) if brows is not None else None, radius_mm)
    lashes_mesh = _gnm_strand_tube_mesh(
        lashes, np.tile(np.array([0.015, 0.012, 0.010], np.float32), (len(lashes), 1)) if lashes is not None else None, radius_mm)
    return brows_mesh, lashes_mesh


class GNMGenerateBrowsLashes(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="GNMGenerateBrowsLashes",
            display_name="GNM Generate Brows & Lashes",
            category=CATEGORY,
            description="Generate procedural eyebrow and upper-eyelash strand meshes from GNM landmarks and head surface, in the same SAFE-Hair template mm space as GNM Blend Shape Studio.",
            search_aliases=["gnm", "brows", "eyebrows", "lashes", "eyelashes", "groom"],
            inputs=[
                GNM_HEAD.Input("gnm", tooltip="Загруженная модель GNM Head из ноды GNM Head Load."),
                GNM_PARAMS.Input("identity", optional=True, tooltip="Коэффициенты личности (выход GNM Head Fit Image / GNM Identity Sample); пусто — шаблон."),
                GNM_PARAMS.Input("expression", optional=True, tooltip="Базовое выражение (выход GNM Head Fit Image / GNM Expression Sample); пусто — нейтральное."),
                io.Int.Input("seed", default=0, min=0, max=2147483647,
                             tooltip="Зерно разброса прядей; одинаковый seed даёт одинаковые брови и ресницы."),
                io.Int.Input("brow_strands", default=220, min=0, max=1000, step=10,
                             tooltip="Количество прядей бровей на сторону; 0 — отключить брови."),
                io.Float.Input("brow_length_mm", default=7.5, min=1.0, max=30.0, step=0.5,
                               tooltip="Длина прядей бровей в мм (до изгиба)."),
                io.Int.Input("lash_strands", default=120, min=0, max=1000, step=10,
                             tooltip="Количество ресниц на верхнее веко; 0 — отключить ресницы."),
                io.Float.Input("lash_length_mm", default=8.5, min=1.0, max=30.0, step=0.5,
                               tooltip="Максимальная длина ресниц в мм (у внешнего уголка глаза)."),
                io.Float.Input("radius_mm", default=0.06, min=0.01, max=2.0, step=0.01,
                               tooltip="Радиус трубок прядей в mm-пространстве SAFE-Hair (для MESH/GLB; в .abc радиус задаётся в SAFE-Hair Save Alembic)."),
            ],
            outputs=[
                io.Mesh.Output(display_name="brows", tooltip="Трубки прядей бровей в мм-пространстве SAFE-Hair; подключаются к SAFE-Hair Save Alembic (вход brows)."),
                io.Mesh.Output(display_name="lashes", tooltip="Трубки ресниц верхних век в мм-пространстве SAFE-Hair; подключаются к SAFE-Hair Save Alembic (вход lashes)."),
            ],
        )

    @classmethod
    def execute(cls, gnm, identity=None, expression=None, seed=0, brow_strands=220, brow_length_mm=7.5,
                lash_strands=120, lash_length_mm=8.5, radius_mm=0.06):
        brows, lashes = _generate_brows_lashes(
            gnm, identity, expression, seed, int(brow_strands), float(brow_length_mm),
            int(lash_strands), float(lash_length_mm), float(radius_mm))
        return io.NodeOutput(brows, lashes)


def _euler_deg(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Yaw (Y) * pitch (X) * roll (Z) rotation in degrees -> GNM axis-angle."""
    cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    cx, sx = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    cz, sz = math.cos(math.radians(roll)), math.sin(math.radians(roll))
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], np.float32)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], np.float32)
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], np.float32)
    return gnm_common.rotation_matrix_to_axis_angles(ry @ rx @ rz)


class GNMHeadLoad(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="GNMHeadLoad",
            display_name="GNM Head Load",
            category=CATEGORY,
            description="Load a GNM Head model (.npz from models/gnm). Download gnm_head.npz for v4 there; the GNM ecosystem repo (github.com/google/gnm) documents the model.",
            search_aliases=["gnm", "parametric head", "3dmm"],
            inputs=[
                io.Combo.Input("model_file", options=_gnm_model_options(),
                               tooltip="Файл модели GNM (.npz) из папки models/gnm (например, v4_0/gnm_head.npz)."),
            ],
            outputs=[GNM_HEAD.Output()],
        )

    @classmethod
    def execute(cls, model_file: str):
        return io.NodeOutput(_load_gnm(model_file))


class GNMExpressionSample(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="GNMExpressionSample",
            display_name="GNM Expression Sample",
            category=CATEGORY,
            description="Sample a GNM expression parameter vector from a semantic label.",
            inputs=[
                io.Combo.Input("label", options=[e.name for e in semantic_sampler.Expression], default="HAPPY",
                               tooltip="Семантическая метка выражения лица (HAPPY, SURPRISE, SMILE_WIDE и т.д.)."),
                io.Float.Input("strength", default=1.0, min=0.0, max=3.0, step=0.05,
                               tooltip="Множитель коэффициентов выражения: 0 — нейтральное лицо, 1 — обычная сила, >1 — утрированно."),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True,
                             tooltip="Зерно генерации коэффициентов выражения; одинаковый seed даёт одинаковое выражение."),
            ],
            outputs=[GNM_PARAMS.Output()],
        )

    @classmethod
    def execute(cls, label: str, strength: float, seed: int):
        vector = _expression_sampler().sample_expression(
            semantic_sampler.Expression[label], num_samples=1,
            rng=np.random.default_rng(seed),
        )[0] * strength
        return io.NodeOutput({"expression": vector})


class GNMIdentitySample(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="GNMIdentitySample",
            display_name="GNM Identity Sample",
            category=CATEGORY,
            description="Sample a GNM identity parameter vector from gender and ethnicity attributes.",
            inputs=[
                io.Combo.Input("gender", options=[g.name for g in semantic_sampler.Gender], default="FEMALE",
                               tooltip="Пол персонажа для сэмплирования коэффициентов личности (FEMALE/MALE)."),
                io.Combo.Input("ethnicity", options=[e.name for e in semantic_sampler.Ethnicity], default="ASIAN",
                               tooltip="Этническая группа для сэмплирования коэффициентов личности."),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True,
                             tooltip="Зерно генерации личности; одинаковый seed даёт одинаковое лицо."),
            ],
            outputs=[GNM_PARAMS.Output()],
        )

    @classmethod
    def execute(cls, gender: str, ethnicity: str, seed: int):
        vector = _identity_sampler().sample_identity(
            semantic_sampler.Gender[gender], semantic_sampler.Ethnicity[ethnicity],
            num_samples=1, rng=np.random.default_rng(seed),
        )[0]
        return io.NodeOutput({"identity": vector})


class GNMHeadFitImage(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="GNMHeadFitImage",
            display_name="GNM Head Fit Image",
            category=CATEGORY,
            description="Fit GNM identity and expression coefficients to a portrait using MediaPipe 468 landmarks (front/3/4) with 3DDFA 68-landmark profile fallback.",
            search_aliases=["gnm", "fit", "portrait", "identity", "face", "profile"],
            inputs=[
                io.Image.Input("image", tooltip="Фронтальный портрет (основной ракурс); с него также берётся выражение лица."),
                GNM_HEAD.Input("gnm", tooltip="Загруженная модель GNM Head из ноды GNM Head Load."),
                io.Boolean.Input("fit_expression", default=True,
                                 tooltip="Подгонять ли выражение лица по фото (выражение берётся только с фронтального изображения)."),
                io.Float.Input("expression_strength", default=1.0, min=0.0, max=3.0, step=0.05,
                               tooltip="Множитель подобранного выражения: 0 — нейтральное лицо, 1 — как на фото."),
                io.Int.Input("iters", default=500, min=50, max=2000, step=50,
                             tooltip="Количество итераций оптимизации identity/expression/позы; больше — точнее, но дольше."),
                io.Boolean.Input("dense_landmarks", default=True,
                                 tooltip="Использовать 468 плотных точек MediaPipe, привязанных к коже GNM (фронт/3-4); выключено — быстрая подгонка по 68 точкам."),
                io.Boolean.Input("use_silhouette", default=True,
                                 tooltip="Подгонять форму лица по маске кожи (Segformer): контур скул/челюсти/лба, помогает силуэту и асимметрии."),
                io.Image.Input("image_side", optional=True,
                               tooltip="Доп. ракурс (3/4 или профиль): подгоняет только позу/камеру для предпросмотра, identity берётся с фронта; профиль через 3DDFA 68."),
                io.Image.Input("image_back", optional=True,
                               tooltip="Доп. вид сзади: подгоняет только позу/камеру; пропускается, если лицо не найдено."),
            ],
            outputs=[
                GNM_PARAMS.Output(),
                io.Image.Output(display_name="preview"),
            ],
        )

    @classmethod
    def execute(cls, image, gnm, fit_expression=True, expression_strength=1.0, iters=500, dense_landmarks=True,
                use_silhouette=True, image_side=None, image_back=None):
        dense = bool(dense_landmarks) and os.path.isfile(DENSE_LANDMARK_FILE)
        if dense_landmarks and not dense:
            logging.warning("GNM Head Fit Image: %s not found, falling back to 68 landmarks", DENSE_LANDMARK_FILE)
        parser = None
        if use_silhouette:
            try:
                parser = _load_face_parser()
            except Exception as e:
                logging.warning("GNM Head Fit Image: face parser unavailable, silhouette disabled: %s", e)
        frames = [image[:1]]
        for extra in (image_side, image_back):
            if extra is not None:
                frames.extend(extra[i:i + 1] for i in range(extra.shape[0]))
        views, imgs, previews = [], [], []
        for vi, frame in enumerate(frames):
            try:
                points, img, kind = _detect_view_points(frame)
            except ValueError as e:
                if vi == 0:
                    raise
                logging.warning("GNM Head Fit Image: skipped extra view %d: %s", vi + 1, e)
                continue
            sil_pts = None
            if parser is not None:
                try:
                    sil_pts = _face_mask_points(*parser, img)
                except Exception as e:
                    logging.warning("GNM Head Fit Image: silhouette mask failed: %s", e)
            if kind == "tddfa":
                obs = points
                preview_obs, keep = obs, None
            elif dense:
                obs = points[:468]
                preview_obs, keep = points[_MEDIAPIPE_68], np.asarray(_MEDIAPIPE_68)
            else:
                obs = points[_MEDIAPIPE_68]
                preview_obs, keep = obs, None
            views.append(dict(obs=obs, kind=kind, dense=dense if kind == "mediapipe" else False,
                              is_front=(len(views) == 0), sil_pts=sil_pts))
            imgs.append(img)
            previews.append((preview_obs, keep))
        with torch.inference_mode(False), torch.enable_grad():
            identity, expression, projs = _fit_gnm_to_landmarks(gnm, views, iters, fit_expression, expression_strength)
        canvases = []
        for img, (preview_obs, keep), proj in zip(imgs, previews, projs):
            if keep is None:
                obs_show, proj_show = preview_obs, proj
            elif keep.dtype == bool:
                obs_show, proj_show = preview_obs[keep], proj[keep]
            else:
                obs_show, proj_show = preview_obs, proj[keep]
            canvases.append(_draw_fit_preview(img, obs_show, proj_show))
        return io.NodeOutput({"identity": identity, "expression": expression}, _join_previews(canvases))


class GNMBlendShapeStudio(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        inputs = [
            GNM_HEAD.Input("gnm", tooltip="Загруженная модель GNM Head из GNM Head Load."),
            GNM_PARAMS.Input("identity", optional=True, tooltip="Коэффициенты личности (выход GNM Head Fit Image / GNM Identity Sample); пусто — шаблон."),
            GNM_PARAMS.Input("expression", optional=True, tooltip="Базовое выражение (выход GNM Head Fit Image / GNM Expression Sample); слайдеры добавляются к нему."),
            io.Mesh.Input("hair", optional=True, tooltip="MESH волос из SAFE-Hair (в мм-пространстве шаблона SAFE-Hair). Голова выравнивается, корни волос притягиваются к голове; привязанные волосы доступны на выходе hair_mesh для экспорта в Alembic."),
            io.Mesh.Input("brows", optional=True, tooltip="MESH бровей из GNM Generate Brows & Lashes (мм-пространство SAFE-Hair); добавляется в 3D-превью и GLB отдельным объектом GNM_Brows."),
            io.Mesh.Input("lashes", optional=True, tooltip="MESH ресниц из GNM Generate Brows & Lashes (мм-пространство SAFE-Hair); добавляется в 3D-превью и GLB отдельным объектом GNM_Lashes."),
            io.String.Input("filename_prefix", default="3d/gnm_blendshape", tooltip="Префикс файла GLB в output (с morph targets / Shape Keys для Blender)."),
        ]
        for name, label in _BLEND_SHAPES:
            inputs.append(io.Float.Input(name, default=0.0, min=0.0, max=1.0, step=0.01,
                                         tooltip=f"Blend Shape вес для выражения {label} (0 — выкл, 1 — полное)."))
        return io.Schema(
            node_id="GNMBlendShapeStudio",
            display_name="GNM Blend Shape Studio",
            category=CATEGORY,
            description="Interactive 3D preview with real-time GNM expression blend shapes; saves GLB with morph targets (Blender Shape Keys) and optional SAFE-Hair hair, brows, lashes.",
            search_aliases=["gnm", "blend shape", "morph", "expression", "preview", "shape keys"],
            is_output_node=True,
            inputs=inputs,
            outputs=[
                io.Mesh.Output(tooltip="Итоговый MESH (голова + волосы + брови + ресницы) с текущими весами Blend Shape, в мм-пространстве SAFE-Hair."),
                io.Mesh.Output(display_name="hair_mesh", tooltip="Привязанные к голове волосы (трубки прядей) — подключается к SAFE-Hair Save Alembic (ABC)."),
            ],
        )

    @classmethod
    def execute(cls, gnm, identity=None, expression=None, hair=None, filename_prefix="3d/gnm_blendshape",
                brows=None, lashes=None, **weights):
        id_vec = (np.asarray(identity["identity"], np.float32)
                  if identity and identity.get("identity") is not None else np.zeros(gnm.identity_dim, np.float32))
        ex_vec = (np.asarray(expression["expression"], np.float32)
                  if expression and expression.get("expression") is not None else np.zeros(gnm.expression_dim, np.float32))
        tpl = np.asarray(gnm.template_vertex_positions, np.float32)
        id_basis = np.asarray(gnm.vertex_identity_basis, np.float32)
        expr_basis = np.asarray(gnm.expression_basis, np.float32)
        head_v = tpl + np.einsum("i,ivc->vc", id_vec, id_basis) + np.einsum("e,evc->vc", ex_vec, expr_basis)
        head_f = np.asarray(gnm.triangles, np.int64)
        head_v = _to_safe_hair_space(head_v)
        target_names = [name for name, _ in _BLEND_SHAPES]
        target_vecs = _blend_target_vectors()
        deltas_mm = [((np.einsum("e,evc->vc", tv, expr_basis) @ _SAFE_HAIR_ROT.T) * _SAFE_HAIR_SCALE).astype(np.float32) for tv in target_vecs]
        w = [float(weights.get(name, 0.0)) for name in target_names]

        if hair is not None:
            head_m = io.Mesh.Type(vertices=torch.from_numpy(head_v.astype(np.float32))[None],
                                  faces=torch.from_numpy(head_f)[None])
            attached = AttachHairToHead.execute(head_m, hair, 25.0, 1.0)[0]
            hair_v = attached.vertices[0].detach().cpu().numpy().astype(np.float32)
            hair_f = attached.faces[0].detach().cpu().numpy().astype(np.int64)
            hair_col = (attached.vertex_colors[0].detach().cpu().numpy().astype(np.float32)
                        if attached.vertex_colors is not None else np.full((hair_v.shape[0], 3), [0.08, 0.05, 0.03], np.float32))
        else:
            hair_v = np.zeros((0, 3), np.float32)
            hair_f = np.zeros((0, 3), np.int64)
            hair_col = np.zeros((0, 3), np.float32)

        skin_col = np.tile(np.array([0.78, 0.62, 0.50, 1.0], np.float32), (head_v.shape[0], 1))
        head_normals = _vertex_normals(head_v, head_f)
        morph_targets = []
        for delta in deltas_mm:
            morphed_normals = _vertex_normals(head_v + delta, head_f)
            morph_targets.append({"positions": delta * 0.001, "normals": morphed_normals - head_normals})
        objects = [dict(
            name="GNM_Head", positions=head_v * 0.001,
            normals=head_normals, colors=skin_col, faces=head_f,
            morph_targets=morph_targets, target_names=target_names, weights=w,
            material="GNM_Skin",
        )]

        def layer_arrays(mesh, fallback):
            if mesh is None:
                return None
            verts = mesh.vertices[0].detach().cpu().numpy().astype(np.float32)
            faces = mesh.faces[0].detach().cpu().numpy().astype(np.int64)
            if mesh.vertex_colors is not None:
                col = mesh.vertex_colors[0].detach().cpu().numpy().astype(np.float32)[:, :3]
            else:
                col = np.tile(np.array(fallback, np.float32), (verts.shape[0], 1))
            return verts, faces, col

        extras = [("GNM_Brows", "GNM_Brows", layer_arrays(brows, (0.10, 0.065, 0.04))),
                  ("GNM_Lashes", "GNM_Lashes", layer_arrays(lashes, (0.015, 0.012, 0.010)))]
        if hair_v.shape[0]:
            hair_rgba = np.concatenate([hair_col[:, :3], np.ones((hair_col.shape[0], 1), np.float32)], axis=1)
            objects.append(dict(
                name="SAFE_Hair", positions=hair_v * 0.001,
                normals=_vertex_normals(hair_v, hair_f), colors=hair_rgba, faces=hair_f,
                material="SAFE_Hair",
            ))
        for name, material, arr in extras:
            if arr is None or arr[0].shape[0] == 0:
                continue
            verts, faces, col = arr
            rgba = np.concatenate([col, np.ones((col.shape[0], 1), np.float32)], axis=1)
            objects.append(dict(
                name=name, positions=verts * 0.001, normals=_vertex_normals(verts, faces),
                colors=rgba, faces=faces, material=material,
            ))

        full_output_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory())
        out_file = f"{filename}_{counter:05}_.glb"
        _write_blendshape_glb(os.path.join(full_output_folder, out_file), objects)

        head_now = head_v + sum(w[i] * deltas_mm[i] for i in range(len(w)))
        mesh_v_parts = [head_now]
        mesh_f_parts = [head_f]
        mesh_c_parts = [skin_col[:, :3]]
        offset = head_v.shape[0]
        if hair_v.shape[0]:
            mesh_v_parts.append(hair_v)
            mesh_f_parts.append(hair_f + offset)
            mesh_c_parts.append(hair_col[:, :3])
            offset += hair_v.shape[0]
        for _, _, arr in extras:
            if arr is None or arr[0].shape[0] == 0:
                continue
            verts, faces, col = arr
            mesh_v_parts.append(verts)
            mesh_f_parts.append(faces + offset)
            mesh_c_parts.append(col)
            offset += verts.shape[0]
        mesh_v = np.concatenate(mesh_v_parts, axis=0)
        faces_all = np.concatenate(mesh_f_parts, axis=0)
        colors = np.concatenate(mesh_c_parts, axis=0)
        mesh = io.Mesh.Type(vertices=torch.from_numpy(mesh_v.astype(np.float32))[None],
                            faces=torch.from_numpy(faces_all)[None],
                            vertex_colors=torch.from_numpy(colors[:, :3])[None])
        hair_mesh = None
        if hair_v.shape[0]:
            hair_mesh = io.Mesh.Type(vertices=torch.from_numpy(hair_v)[None],
                                     faces=torch.from_numpy(hair_f)[None],
                                     vertex_colors=torch.from_numpy(hair_col[:, :3])[None])
        return io.NodeOutput(mesh, hair_mesh, ui=ui.Saved3DModels([ui.SavedResult(out_file, subfolder, io.FolderType.output)]))


class AttachHairToHead(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="AttachHairToHead",
            display_name="Attach Hair To Head",
            category=CATEGORY,
            description="Pull hair root rings onto the head surface and smoothly bend the proximal strand sections toward the head. The head mesh is not modified.",
            inputs=[
                io.Mesh.Input("head", tooltip="MESH головы (не изменяется; должен быть в том же пространстве, что и волосы)."),
                io.Mesh.Input("hair", tooltip="MESH волос из SAFE-Hair (трубки прядей, strand-major раскладка)."),
                io.Float.Input("pull_length", default=25.0, min=0.0, max=200.0, step=1.0,
                               tooltip="Длина участка пряди от корня (мм), на котором плавно затухает смещение к голове; 0 — только корневое кольцо."),
                io.Float.Input("strength", default=1.0, min=0.0, max=1.0, step=0.05,
                               tooltip="Сила притяжения корней к поверхности головы: 1 — полностью, 0 — отключить."),
            ],
            outputs=[io.Mesh.Output()],
        )

    @classmethod
    def execute(cls, head, hair, pull_length=25.0, strength=1.0):
        if strength <= 0:
            return io.NodeOutput(hair)
        verts = hair.vertices[0]
        V = int(verts.shape[0])
        F = int(hair.faces.shape[1])
        numer = V - F // 2
        if F % 2 or numer % 3 or numer <= 0:
            return io.NodeOutput(hair)
        S = numer // 3
        if S <= 0 or V % (3 * S):
            return io.NodeOutput(hair)
        T = V // (3 * S)
        if T < 2 or F != 6 * S * (T - 1):
            return io.NodeOutput(hair)
        device = verts.device
        layout = verts.detach().cpu().numpy().astype(np.float64).reshape(S, T, 3, 3)
        centers = layout.mean(axis=2)
        roots = centers[:, 0, :]
        head_np = head.vertices[0].detach().cpu().numpy().astype(np.float64)
        faces_np = head.faces[0].detach().cpu().numpy().astype(np.int64)
        head_mesh = trimesh.Trimesh(head_np, faces_np, process=False)
        closest, _, _ = trimesh.proximity.closest_point(head_mesh, roots)
        center = head_mesh.bounds.mean(0)
        outward = closest - center
        outward = outward / (np.linalg.norm(outward, axis=1, keepdims=True) + 1e-9)
        target = closest + outward * 0.2
        disp = (target - roots) * float(strength)
        seg = np.linalg.norm(centers[:, 1:] - centers[:, :-1], axis=-1)
        cum = np.concatenate([np.zeros((S, 1)), np.cumsum(seg, axis=1)], axis=1)
        if pull_length > 0:
            w = np.clip(1.0 - cum / float(pull_length), 0.0, 1.0) ** 2
        else:
            w = np.zeros((S, T))
            w[:, 0] = 1.0
        layout = layout + w[:, :, None, None] * disp[:, None, None, :]
        new_v = torch.from_numpy(layout.reshape(V, 3).astype(np.float32)).to(device)
        colors = hair.vertex_colors.clone() if hair.vertex_colors is not None else None
        return io.NodeOutput(io.Mesh.Type(vertices=new_v[None], faces=hair.faces.clone(), vertex_colors=colors))


class MeshCombine(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MeshCombine",
            display_name="Combine Meshes (MESH)",
            category="3d",
            description="Concatenate native MESH inputs into one MESH. scale/translate/rotate are applied to every input before combining, to align meshes from different coordinate spaces (e.g. GNM Head into the SAFE-Hair template space: scale 1217.2, translate (-1.4, -326, -72.2), rotate (4.37, -0.95, -0.36)).",
            inputs=[
                io.Mesh.Input("mesh_a", tooltip="Первый MESH для объединения (обязательный)."),
                io.Mesh.Input("mesh_b", optional=True, tooltip="Второй MESH (например, волосы SAFE-Hair)."),
                io.Mesh.Input("mesh_c", optional=True, tooltip="Третий MESH (опционально)."),
                io.Float.Input("scale", default=1.0,
                               tooltip="Масштаб всех входных мешей перед объединением."),
                io.Float.Input("translate_x", default=0.0,
                               tooltip="Смещение по X после поворота и масштабирования (в единицах меша)."),
                io.Float.Input("translate_y", default=0.0,
                               tooltip="Смещение по Y после поворота и масштабирования."),
                io.Float.Input("translate_z", default=0.0,
                               tooltip="Смещение по Z после поворота и масштабирования."),
                io.Float.Input("rotate_x", default=0.0,
                               tooltip="Поворот всех мешей вокруг X в градусах (применяется первым)."),
                io.Float.Input("rotate_y", default=0.0,
                               tooltip="Поворот всех мешей вокруг Y в градусах (после X)."),
                io.Float.Input("rotate_z", default=0.0,
                               tooltip="Поворот всех мешей вокруг Z в градусах (после X и Y)."),
            ],
            outputs=[io.Mesh.Output()],
        )

    @classmethod
    def execute(cls, mesh_a, mesh_b=None, mesh_c=None, scale=1.0,
                translate_x=0.0, translate_y=0.0, translate_z=0.0,
                rotate_x=0.0, rotate_y=0.0, rotate_z=0.0):
        meshes = [m for m in (mesh_a, mesh_b, mesh_c) if m is not None]
        device = mesh_a.vertices.device
        has_colors = any(m.vertex_colors is not None for m in meshes)
        color_channels = 4 if any(m.vertex_colors is not None and m.vertex_colors.shape[-1] == 4 for m in meshes) else 3
        vertices, faces, colors = [], [], []
        rx, ry, rz = (math.radians(v) for v in (rotate_x, rotate_y, rotate_z))
        Rx = torch.tensor([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]],
                          dtype=torch.float32, device=device)
        Ry = torch.tensor([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]],
                          dtype=torch.float32, device=device)
        Rz = torch.tensor([[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]],
                          dtype=torch.float32, device=device)
        rotation = Rz @ Ry @ Rx
        count = 0
        offset = torch.tensor([translate_x, translate_y, translate_z], dtype=torch.float32, device=device)
        for mesh in meshes:
            v = ((mesh.vertices[0].to(device=device, dtype=torch.float32) @ rotation.T) * scale + offset).to(device)
            vertices.append(v)
            faces.append((mesh.faces[0] + count).to(device))
            if has_colors:
                vc = mesh.vertex_colors[0] if mesh.vertex_colors is not None else None
                if vc is None:
                    vc = torch.ones((v.shape[0], color_channels), dtype=torch.float32, device=device)
                else:
                    vc = vc.to(device=device, dtype=torch.float32)
                    if vc.shape[-1] < color_channels:
                        vc = torch.cat([vc, torch.ones((vc.shape[0], color_channels - vc.shape[-1]), dtype=vc.dtype, device=device)], dim=-1)
                    elif vc.shape[-1] > color_channels:
                        vc = vc[:, :color_channels]
                colors.append(vc)
            count += v.shape[0]
        return io.NodeOutput(io.Mesh.Type(
            vertices=torch.cat(vertices)[None], faces=torch.cat(faces)[None],
            vertex_colors=torch.cat(colors)[None] if has_colors else None))


class GNMHeadGenerate(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="GNMHeadGenerate",
            display_name="GNM Head Generate",
            category=CATEGORY,
            description="Evaluate the GNM Head model into a MESH from identity/expression parameters and pose.",
            inputs=[
                GNM_HEAD.Input("gnm", tooltip="Загруженная модель GNM Head из ноды GNM Head Load."),
                GNM_PARAMS.Input("identity", optional=True,
                                 tooltip="Коэффициенты личности: выход GNM Head Fit Image или GNM Identity Sample; пусто — шаблонное лицо."),
                GNM_PARAMS.Input("expression", optional=True,
                                 tooltip="Коэффициенты выражения: выход GNM Head Fit Image или GNM Expression Sample; пусто — нейтральное лицо."),
                io.Float.Input("head_yaw", default=0.0, min=-90.0, max=90.0, step=1.0,
                               tooltip="Поворот головы влево/вправо (yaw), градусы."),
                io.Float.Input("head_pitch", default=0.0, min=-90.0, max=90.0, step=1.0,
                               tooltip="Наклон головы вверх/вниз (pitch), градусы."),
                io.Float.Input("head_roll", default=0.0, min=-90.0, max=90.0, step=1.0,
                               tooltip="Наклон головы к плечу (roll), градусы."),
                io.Float.Input("eye_yaw", default=0.0, min=-45.0, max=45.0, step=1.0,
                               tooltip="Поворот обоих глаз влево/вправо, градусы."),
                io.Float.Input("eye_pitch", default=0.0, min=-45.0, max=45.0, step=1.0,
                               tooltip="Поворот обоих глаз вверх/вниз, градусы."),
                io.Float.Input("translate_x", default=0.0,
                               tooltip="Смещение головы по X (в координатах GNM, метры)."),
                io.Float.Input("translate_y", default=0.0,
                               tooltip="Смещение головы по Y (в координатах GNM, метры)."),
                io.Float.Input("translate_z", default=0.0,
                               tooltip="Смещение головы по Z (в координатах GNM, метры)."),
            ],
            outputs=[io.Mesh.Output()],
        )

    @classmethod
    def execute(cls, gnm: gnm_numpy.GNM, identity: dict | None = None, expression: dict | None = None,
                head_yaw=0.0, head_pitch=0.0, head_roll=0.0, eye_yaw=0.0, eye_pitch=0.0,
                translate_x=0.0, translate_y=0.0, translate_z=0.0):
        device = comfy.model_management.get_torch_device()
        model = gnm_pytorch.GNM.from_gnm(gnm)
        identity_vec = None
        expression_vec = None
        # GNM keeps its bases on CPU; the model is small, so evaluate there.
        if identity and identity.get("identity") is not None:
            identity_vec = torch.from_numpy(np.asarray(identity["identity"], np.float32))
        if expression and expression.get("expression") is not None:
            expression_vec = torch.from_numpy(np.asarray(expression["expression"], np.float32))

        rotations = np.zeros((gnm.num_joints, 3), np.float32)
        head = _euler_deg(head_yaw, head_pitch, head_roll)
        eyes = _euler_deg(eye_yaw, eye_pitch, 0.0)
        rotations[gnm.joint_names.index("head")] = head
        rotations[gnm.joint_names.index("left_eye")] = eyes
        rotations[gnm.joint_names.index("right_eye")] = eyes
        translations = np.array([[translate_x, translate_y, translate_z]], np.float32)

        vertices = model(
            identity_vec[None] if identity_vec is not None else None,
            expression_vec[None] if expression_vec is not None else None,
            torch.from_numpy(rotations)[None],
            torch.from_numpy(translations),
        ).to(device)
        faces = torch.from_numpy(gnm.triangles.astype(np.int64)).to(device)[None]
        return io.NodeOutput(io.Mesh.Type(vertices=vertices, faces=faces))
