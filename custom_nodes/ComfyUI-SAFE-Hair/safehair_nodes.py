import glob
import logging
import math
import os
import shutil
import subprocess
import sys
import tempfile
import uuid

import cv2
import numpy as np
import onnxruntime as ort
import torch
from PIL import Image
from typing_extensions import override

import folder_paths
from comfy_api.latest import ComfyExtension, io, Types, ui

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
_BLENDER_EXPORT_SCRIPT = os.path.join(PKG_DIR, "blender_export_hair_alembic.py")
SAFE_HAIR_PKG = os.path.join(PKG_DIR, "SAFE-Hair")
if SAFE_HAIR_PKG not in sys.path:
    sys.path.insert(0, SAFE_HAIR_PKG)

MODELS_DIR = os.path.join(folder_paths.models_dir, "safe_hair")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(os.path.join(MODELS_DIR, "curl"), exist_ok=True)
folder_paths.add_model_folder_path("safe_hair", MODELS_DIR)
folder_paths.add_model_folder_path("safe_hair_curl", os.path.join(MODELS_DIR, "curl"))

SafeHairModel = io.Custom("SAFEHAIR_MODEL")

# single-slot cache: the loaded system is keyed by checkpoint path, replaced when another is requested
_cache = {}
_pre_cache = {}

_GNM_DIR = os.path.join(folder_paths.models_dir, "gnm")


def _scrfd_detect_rgb(img):
    sess = ort.InferenceSession(os.path.join(_GNM_DIR, "det_10g.onnx"), providers=["CPUExecutionProvider"])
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


def _profile_landmarks_3ddfa(img_rgb):
    det_path = os.path.join(_GNM_DIR, "det_10g.onnx")
    tddfa_path = os.path.join(_GNM_DIR, "mb1_120x120.onnx")
    base_path = os.path.join(_GNM_DIR, "tddfa_head_v3.npz")
    if not (os.path.isfile(det_path) and os.path.isfile(tddfa_path) and os.path.isfile(base_path)):
        return None
    dets = _scrfd_detect_rgb(img_rgb)
    if not dets:
        return None
    left, top, right, bottom = dets[0][0]
    old_size = (right - left + bottom - top) / 2
    cx = right - (right - left) / 2.0
    cy = bottom - (bottom - top) / 2.0 + old_size * 0.14
    size = int(old_size * 1.58)
    sx, sy, ex, ey = [int(round(v)) for v in (cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2)]
    dh, dw = ey - sy, ex - sx
    crop = np.zeros((dh, dw, 3), np.uint8)
    sx0, sy0, ex0, ey0 = max(0, sx), max(0, sy), min(img_rgb.shape[1], ex), min(img_rgb.shape[0], ey)
    dsx, dsy = sx0 - sx, sy0 - sy
    crop[dsy:dsy + (ey0 - sy0), dsx:dsx + (ex0 - sx0)] = img_rgb[sy0:ey0, sx0:ex0, ::-1]
    crop = cv2.resize(crop, (120, 120), interpolation=cv2.INTER_LINEAR)
    inp = (crop.astype(np.float32).transpose(2, 0, 1)[None] - 127.5) / 128.0
    sess = ort.InferenceSession(tddfa_path, providers=["CPUExecutionProvider"])
    out = sess.run(None, {sess.get_inputs()[0].name: inp})[0].flatten()
    base = np.load(base_path)
    param = out * base["std"] + base["mean"]
    R_ = param[:12].reshape(3, 4)
    R, offset = R_[:, :3], R_[:, 3:4]
    shp = param[12:52].reshape(-1, 1)
    exp = param[52:].reshape(-1, 1)
    pts = R @ (base["u_base"] + base["w_shp_base"] @ shp + base["w_exp_base"] @ exp).reshape(3, -1, order="F") + offset
    pts[0] -= 1
    pts[2] -= 1
    pts[1] = 120 - pts[1]
    pts[0] = pts[0] * (ex - sx) / 120 + sx
    pts[1] = pts[1] * (ey - sy) / 120 + sy
    return np.stack([pts[0], pts[1]], axis=1).astype(np.float32)


def _drop_preprocessor():
    pre = _pre_cache.get("pre")
    if pre is not None:
        pre.landmarker.close()
    _pre_cache.clear()


def get_safehair(ckpt_path, curl_path, template_path):
    key = (ckpt_path, curl_path, template_path)
    if _cache.get("key") != key:
        from safe_hair.system import load_system
        from safe_hair.curl import CurlBank
        overrides = None
        if template_path and template_path != "auto":
            overrides = {"template": {"cache": template_path}}
        _drop_preprocessor()
        _cache.clear()
        model, cfg, _ = load_system(ckpt_path, device="cuda" if torch.cuda.is_available() else "cpu", with_flow=True, overrides=overrides)
        model.eval()
        bank = CurlBank.load(curl_path).to(next(model.parameters()).device) if curl_path and curl_path != "none" else None
        _cache["key"] = key
        _cache["model"] = model
        _cache["cfg"] = cfg
        _cache["bank"] = bank
    return _cache["model"], _cache["cfg"], _cache["bank"]


def get_preprocessor(head, device):
    if _pre_cache.get("device") != device or _pre_cache.get("head") is not head:
        from safe_hair.wild import Preprocessor
        cache = getattr(head, "cache_path", None)
        parsing = os.path.join(MODELS_DIR, "face_parsing")
        landmarker = os.path.join(_GNM_DIR, "face_landmarker.task")
        if not os.path.isdir(parsing):
            raise FileNotFoundError(f"Face parser not found: {parsing}. Run scripts/download_models.py to download it.")
        if not os.path.isfile(landmarker):
            raise FileNotFoundError(f"Face landmarker not found: {landmarker}. Run scripts/download_models.py to download it.")
        _drop_preprocessor()
        pre = Preprocessor(head.mesh, os.path.splitext(cache)[0] + "_landmarks.npz" if cache else None, device=device,
                           parsing_model=parsing, landmarker_path=landmarker,
                           profile_landmark_fn=_profile_landmarks_3ddfa)
        _pre_cache["device"] = device
        _pre_cache["head"] = head
        _pre_cache["pre"] = pre
    return _pre_cache["pre"]


class SAFEHairLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SAFEHairLoader",
            display_name="SAFE-Hair Loader",
            category="SAFE-Hair",
            description="Load the SAFE-Hair checkpoint from models/safe_hair (put safehair_hair20k.pt there).",
            inputs=[
                io.Combo.Input("checkpoint", options=folder_paths.get_filename_list("safe_hair"),
                               tooltip="Чекпоинт SAFE-Hair (.pt) из models/safe_hair (например, safehair_hair20k.pt)."),
                io.Combo.Input("curl_bank", options=["none"] + folder_paths.get_filename_list("safe_hair_curl"),
                               tooltip="Банк завитков curl_bank.npz из models/safe_hair/curl; none — отключить синтез завитков."),
                io.Combo.Input("template", options=["auto"] + folder_paths.get_filename_list("safe_hair"),
                               tooltip="Шаблон головы usc_template.npz из models/safe_hair; auto — путь из конфига чекпоинта (может не найтись, лучше выбрать файл явно)."),
            ],
            outputs=[SafeHairModel.Output(display_name="safehair")],
        )

    @classmethod
    def execute(cls, checkpoint, curl_bank, template):
        if not checkpoint:
            raise FileNotFoundError("No SAFE-Hair checkpoint found. Put safehair_hair20k.pt into models/safe_hair/.")
        ckpt_path = folder_paths.get_full_path("safe_hair", checkpoint)
        curl_path = None if curl_bank == "none" else folder_paths.get_full_path("safe_hair_curl", curl_bank)
        tpl = folder_paths.get_full_path("safe_hair", template) if template != "auto" else None
        with torch.inference_mode(False), torch.no_grad():  # normal (non-inference) tensors for refine's autograd
            model, cfg, bank = get_safehair(ckpt_path, curl_path, tpl)
        return io.NodeOutput({"model": model, "cfg": cfg, "bank": bank})


def _resample_strands(pts, n):
    # pts: (N, P, 3) -> (N, n, 3), uniformly by arc length along each full strand.
    N, P, _ = pts.shape
    if P == n:
        return pts
    seg = (pts[:, 1:] - pts[:, :-1]).norm(dim=-1)
    cum = torch.cat([torch.zeros(N, 1, device=pts.device, dtype=pts.dtype), seg.cumsum(1)], dim=1)
    t = torch.linspace(0.0, 1.0, n, device=pts.device, dtype=pts.dtype)[None, :] * cum[:, -1:]
    idx = (torch.searchsorted(cum, t, right=True) - 1).clamp(0, P - 2)
    p0 = pts.gather(1, idx[..., None].expand(-1, -1, 3))
    p1 = pts.gather(1, (idx + 1)[..., None].expand(-1, -1, 3))
    c0 = cum.gather(1, idx)
    c1 = cum.gather(1, idx + 1)
    alpha = ((t - c0) / (c1 - c0).clamp_min(1e-9))[..., None]
    return p0.lerp(p1, alpha)


def _resample_pts_colors(pts, colors, n):
    # Resample strand points by arc length, interpolating per-point colors with the same alpha.
    N, P, _ = pts.shape
    if P == n:
        return pts, colors
    seg = (pts[:, 1:] - pts[:, :-1]).norm(dim=-1)
    cum = torch.cat([torch.zeros(N, 1, device=pts.device, dtype=pts.dtype), seg.cumsum(1)], dim=1)
    t = torch.linspace(0.0, 1.0, n, device=pts.device, dtype=pts.dtype)[None, :] * cum[:, -1:]
    idx = (torch.searchsorted(cum, t, right=True) - 1).clamp(0, P - 2)
    c0, c1 = cum.gather(1, idx), cum.gather(1, idx + 1)
    alpha = ((t - c0) / (c1 - c0).clamp_min(1e-9))[..., None]

    def interp(x):
        x0 = x.gather(1, idx[..., None].expand(-1, -1, x.shape[-1]))
        x1 = x.gather(1, (idx + 1)[..., None].expand(-1, -1, x.shape[-1]))
        return x0.lerp(x1, alpha)

    return interp(pts), interp(colors)


def _select_strand_indices(count, max_strands, device):
    if max_strands > 0 and count > max_strands:
        return torch.linspace(0, count - 1, max_strands, device=device).round().long()
    return torch.arange(count, device=device)


def strand_tube_mesh(pts, colors, max_strands=10000, max_points=16, radius=0.8):
    # pts: (N, T, 3) in canonical mm, y up. Build a low-poly tube per strand for the MESH preview output.
    pts = torch.as_tensor(pts, dtype=torch.float32)
    T = max_points
    idx = _select_strand_indices(pts.shape[0], max_strands, pts.device)
    if len(idx) != pts.shape[0]:
        pts = pts[idx]
        if colors is not None:
            colors = colors[idx]
    pts = _resample_strands(pts, T)
    S = pts.shape[0]
    d = torch.zeros_like(pts)
    d[:, 1:-1] = pts[:, 2:] - pts[:, :-2]
    d[:, 0] = pts[:, 1] - pts[:, 0]
    d[:, -1] = pts[:, -1] - pts[:, -2]
    d = d / (d.norm(dim=-1, keepdim=True) + 1e-9)
    ref = torch.tensor([0.0, 1.0, 0.0], device=d.device)
    use_y = (d * ref).sum(-1, keepdim=True).abs() < 0.9
    ref_vec = torch.where(use_y, ref.expand_as(d), torch.tensor([1.0, 0.0, 0.0], device=d.device))
    u = torch.nn.functional.normalize(torch.cross(d, ref_vec, dim=-1), dim=-1)
    v = torch.cross(d, u, dim=-1)
    ang = torch.tensor([0.0, 2.0944, 4.1888], device=d.device)
    offs = radius * (ang.cos().view(1, 1, 3, 1) * u.unsqueeze(2) + ang.sin().view(1, 1, 3, 1) * v.unsqueeze(2))
    verts = (pts.unsqueeze(2) + offs).reshape(S * T * 3, 3)
    s_idx = (torch.arange(S, device=d.device) * T * 3)[:, None, None]
    ring = (torch.arange(T - 1, device=d.device)[None, :, None] * 3)
    side = torch.arange(3, device=d.device)[None, None, :]
    f0 = s_idx + ring + side
    f1 = s_idx + ring + (side + 1) % 3
    faces = torch.stack([f0, f0 + 3, f1 + 3, f0, f1 + 3, f1], dim=-1).reshape(-1, 3)
    vertex_colors = None
    if colors is not None:
        vc = torch.as_tensor(colors, dtype=torch.float32).to(verts.device)
        if vc.dim() == 3:
            vc = vc.mean(1)
        vertex_colors = vc.repeat_interleave(T * 3, dim=0)
    return Types.MESH(vertices=verts.unsqueeze(0), faces=faces.to(torch.int64).unsqueeze(0), vertex_colors=None if vertex_colors is None else vertex_colors.unsqueeze(0))


class SAFEHairReconstruct(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SAFEHairReconstruct",
            display_name="SAFE-Hair Reconstruct",
            category="SAFE-Hair",
            description="Reconstruct an exportable 3D groom (strands) from a single portrait.",
            inputs=[
                io.Image.Input("image", tooltip="Основной фронтальный портрет для реконструкции причёски."),
                SafeHairModel.Input("safehair", tooltip="Загруженная модель SAFE-Hair из ноды SAFE-Hair Loader."),
                io.Int.Input("seed", default=-1, min=-1, max=2147483647,
                             tooltip="-1 — seed из чекпоинта; другое число меняет набор/раскладку прядей."),
                io.Float.Input("fill", default=0.5, min=0.1, max=1.0, step=0.05,
                               tooltip="Заполнение кадра головой: доля высоты входного изображения (0.5 — стандарт)."),
                io.Boolean.Input("refine", default=True,
                                 tooltip="Подгонять пряди под маску волос на фото (test-time refinement); выключение ускоряет."),
                io.Int.Input("iters", default=500, min=0, max=5000, step=50,
                             tooltip="Количество итераций refine; больше — точнее подгонка, но дольше."),
                io.Float.Input("curl_gain", default=-1.0, min=-1.0, max=10.0, step=0.1,
                               tooltip="Сила синтеза завитков; -1 — значение из чекпоинта, 0 — отключить завитки."),
                io.Float.Input("min_occupancy", default=0.5, min=0.05, max=0.95, step=0.02,
                               tooltip="Порог occupancy фолликулов: меньше — гуще (больше прядей), больше — реже."),
                io.Int.Input("mesh_strands", default=10000, min=0, max=32768, step=500,
                             tooltip="Максимум прядей в MESH/GLB/ABC (0 — все); экспортируемый OBJ всегда содержит все пряди."),
                io.Int.Input("mesh_points", default=16, min=4, max=64, step=2,
                             tooltip="Точек на прядь в MESH/GLB/ABC; больше — плавнее изгибы, но тяжелее файл."),
                io.Image.Input("image_side", optional=True,
                               tooltip="Доп. вид сбоку/3-4 (экспериментальный multi-view merge в каноническом пространстве; профиль через 3DDFA)."),
                io.Image.Input("image_back", optional=True,
                               tooltip="Доп. вид сзади (multi-view merge; пропускается, если лицо не найдено)."),
            ],
            outputs=[
                io.Image.Output(display_name="preview"),
                io.Mesh.Output(display_name="mesh"),
                io.File3DOBJ.Output(display_name="obj"),
                io.Mesh.Output(display_name="guides", tooltip="Guide-пряди (подмножество mesh-прядей SAFE-Hair) для Attach Hair To Head и Alembic."),
            ],
        )

    @classmethod
    def execute(cls, image, safehair, seed=-1, fill=0.5, refine=True, iters=500, curl_gain=-1.0,
                min_occupancy=0.5, mesh_strands=10000, mesh_points=16, image_side=None, image_back=None):
        # ComfyUI runs nodes in torch.inference_mode(), whose tensors cannot be used in refine's autograd.
        with torch.inference_mode(False), torch.no_grad():
            return cls._execute(image, safehair, seed, fill, refine, iters, curl_gain, min_occupancy,
                                mesh_strands, mesh_points, image_side, image_back)

    @classmethod
    def _execute(cls, image, safehair, seed, fill, refine, iters, curl_gain, min_occupancy,
                 mesh_strands, mesh_points, image_side, image_back):
        from safe_hair.infer_wild import preview, to_tensor
        from safe_hair.curl import add_curls
        from safe_hair.refine import Target, Torso, refine
        from safe_hair.wild import camera, reframe
        from safe_hair.appearance import estimate_hair_colors
        from safe_hair.export import build_guide_families, export_asset, strand_features
        import trimesh

        model, cfg, bank = safehair["model"], safehair["cfg"], safehair["bank"]
        device = next(model.parameters()).device
        rc = cfg.render
        steps, cfg_scale = int(cfg.infer.steps), float(cfg.infer.cfg_scale)
        tau = float(min_occupancy)
        seed = int(seed) if seed >= 0 else int(cfg.infer.seed)
        if curl_gain < 0:
            from omegaconf import OmegaConf
            curl_gain = float(OmegaConf.select(cfg, "infer.curl_gain", default=1.3))

        head = model.template
        pre = get_preprocessor(head, str(device))

        def process_view(frame):
            img_np = (frame[0].clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
            tmp_path = os.path.join(folder_paths.get_temp_directory(), f"safehair_{uuid.uuid4().hex}.png")
            Image.fromarray(img_np).save(tmp_path)
            try:
                with torch.enable_grad():  # fit_camera optimizes the camera with autograd
                    p = pre(tmp_path)
            finally:
                if os.path.isfile(tmp_path):
                    os.remove(tmp_path)
            img_in, cam_in_d, (mask_in,) = reframe(p["img"], p["cam"], [p["cues"].hair], fill=fill, head_height=float(rc.head_height))
            cam_in = camera(cam_in_d).to(device)
            if cam_in.size != int(rc.size):
                cam_in.K[:, :2] *= int(rc.size) / cam_in.size
                cam_in.size = int(rc.size)
            x = to_tensor(img_in, int(rc.size))
            cond = model.conditioner(x[None].to(device), cam_in)
            gen = torch.Generator(device=device).manual_seed(seed)
            zn = model.sample_latent(cond, steps, cfg_scale, generator=gen)
            pred = model.decode(model.denormalize(zn))
            act = pred["occ"][0] > tau
            if not bool(act.any()):
                raise ValueError(f"SAFE-Hair Reconstruct: no active strands at min_occupancy={tau}; lower min_occupancy.")
            rec = dict(pts=pred["pts"][0][act], fol_idx=pred["fol_idx"][act], uv=model.decoder.fol_uv[act],
                       occ=pred["occ"][0][act], desc=pred["desc"][0][act], vis=cond["vis"][0, 0].reshape(-1))
            if bank is not None and curl_gain > 0:
                rec["pts"] = add_curls(rec["pts"], rec["desc"][:, 1], bank, gain=curl_gain, head=head,
                                       generator=torch.Generator(device=device).manual_seed(seed))
            mask_t = torch.from_numpy(cv2.resize(mask_in.astype(np.float32), (int(rc.size),) * 2, interpolation=cv2.INTER_AREA) > 0.5)
            if refine:
                with torch.enable_grad():  # refine optimizes strand deformation with autograd
                    torso = Torso()
                    bust = trimesh.util.concatenate([head.mesh, torso.mesh()])
                    tg = Target(p["cues"], camera(p["cam"]), p["cam"]["head_scale"], bust, device=device)
                    Q, info = refine(rec["pts"].cpu().numpy(), tg, head, torso, pre.chin_y, iters=iters, seed=seed)
                    pts = torch.from_numpy(Q).to(device)
                t = tg.hair.cpu().numpy()
                m = info["mask"]
                overlay = (np.stack([m & ~t, m & t, t & ~m], -1) * 255).astype(np.uint8)
            else:
                pts = rec["pts"]
                overlay = np.zeros((int(rc.size), int(rc.size), 3), np.uint8)
            app = estimate_hair_colors(pts, x, cam_in, head.surface_samples(), hair_mask=mask_t)
            H = math.isqrt(rec["vis"].numel())
            if H * H == rec["vis"].numel():
                cu = (rec["uv"][:, 0] * H).long().clamp(0, H - 1)
                cv = (rec["uv"][:, 1] * H).long().clamp(0, H - 1)
                root_vis = rec["vis"][cv * H + cu]
            else:
                root_vis = torch.ones(rec["uv"].shape[0], dtype=torch.bool, device=device)
            return dict(p=p, cam_in=cam_in, rec=rec, pts=pts, overlay=overlay, colors=app["colors"], root_vis=root_vis)

        frames = [image[:1]]
        for extra in (image_side, image_back):
            if extra is not None:
                frames.extend(extra[i:i + 1] for i in range(extra.shape[0]))
        views = []
        for vi, frame in enumerate(frames):
            try:
                views.append(process_view(frame))
            except Exception as e:
                if vi == 0:
                    raise
                logging.warning("SAFE-Hair: skipped extra view %d: %s", vi + 1, e)

        meta = dict(steps=steps, seed=seed, curl_gain=curl_gain if bank is not None else 0.0, min_occupancy=tau)
        if len(views) == 1:
            v = views[0]
            rec, pts, colors = v["rec"], v["pts"], v["colors"]
            fol_idx, uv, occ, desc = rec["fol_idx"], rec["uv"], rec["occ"], rec["desc"]
            p, cam_in, overlay, raw_pts = v["p"], v["cam_in"], v["overlay"], rec["pts"]
        else:
            # Experimental multi-view merge: canonical follicles are shared between all views,
            # so pick for each root the visible view with the highest occupancy.
            n_fol = model.decoder.fol_uv.shape[0]
            t_points = max(v["pts"].shape[1] for v in views)
            for v in views:
                if v["pts"].shape[1] != t_points:
                    v["pts"], v["colors"] = _resample_pts_colors(v["pts"], v["colors"], t_points)
            sel = torch.full((n_fol,), -1, dtype=torch.long, device=device)
            best = torch.full((n_fol,), -1.0, dtype=torch.float32, device=device)
            for vi, v in enumerate(views):
                fol = v["rec"]["fol_idx"].to(device)
                occ_v = v["rec"]["occ"].to(device)
                cand = v["root_vis"] & (occ_v > best[fol])
                sel[fol[cand]] = vi
                best[fol[cand]] = occ_v[cand]
            # Roots hidden from every view keep the frontal reconstruction as fallback.
            for vi, v in enumerate(views):
                fol = v["rec"]["fol_idx"].to(device)
                fill = sel[fol] < 0
                sel[fol[fill]] = vi
            fol_parts, pts_parts, occ_parts, desc_parts, col_parts = [], [], [], [], []
            for vi, v in enumerate(views):
                fol = v["rec"]["fol_idx"].to(device)
                chosen = torch.nonzero(sel[fol] == vi, as_tuple=False).squeeze(1)
                if chosen.numel() == 0:
                    continue
                fol_parts.append(fol[chosen])
                pts_parts.append(v["pts"][chosen])
                occ_parts.append(v["rec"]["occ"].to(device)[chosen])
                desc_parts.append(v["rec"]["desc"].to(device)[chosen])
                col_parts.append(v["colors"][chosen])
            fol_all = torch.cat(fol_parts)
            order = torch.argsort(fol_all)
            fol_idx = fol_all[order]
            pts = torch.cat(pts_parts)[order]
            occ = torch.cat(occ_parts)[order]
            desc = torch.cat(desc_parts)[order]
            colors = torch.cat(col_parts)[order]
            uv = model.decoder.fol_uv[fol_idx]
            v0 = views[0]
            p, cam_in, overlay, raw_pts = v0["p"], v0["cam_in"], v0["overlay"], v0["rec"]["pts"]
            meta["multiview_views"] = len(views)

        prefix = os.path.join(folder_paths.get_output_directory(), f"safehair_{uuid.uuid4().hex}")
        files = export_asset(prefix, pts, fol_idx, uv, occ, desc, int(cfg.infer.n_guides), float(cfg.infer.guide_alpha),
                             float(cfg.infer.guide_beta), formats=("npz", "ply", "obj"), meta=meta, colors=colors)
        prev_path = prefix + "_preview.jpg"
        preview(model, rc, p["img"], overlay, raw_pts, pts, cam_in, prev_path)
        prev = torch.from_numpy(np.asarray(Image.open(prev_path).convert("RGB"))).float().unsqueeze(0) / 255.0

        max_strands = int(mesh_strands)
        max_points = int(mesh_points)
        mesh = strand_tube_mesh(pts.cpu().numpy(), colors.cpu().numpy(), max_strands=max_strands, max_points=max_points)
        guide_mesh = None
        n_guides = int(cfg.infer.n_guides)
        if n_guides > 0:
            family = build_guide_families(
                uv.detach().float().cpu(), strand_features(pts.detach().float().cpu()), n_guides,
                float(cfg.infer.guide_alpha), float(cfg.infer.guide_beta))
            selected = _select_strand_indices(pts.shape[0], max_strands, pts.device).cpu().numpy()
            guide_ids = family["guides"].numpy()
            guide_mask = np.isin(selected, guide_ids)
            if guide_mask.any():
                guide_sel = torch.from_numpy(selected[guide_mask]).to(pts.device)
                guide_mesh = strand_tube_mesh(pts[guide_sel].cpu().numpy(), colors[guide_sel].cpu().numpy(),
                                              max_strands=0, max_points=max_points)
        return io.NodeOutput(prev, mesh, Types.File3D(files["obj"]), guide_mesh)


def _find_blender(blender_path):
    if blender_path and blender_path.strip():
        candidate = os.path.expanduser(blender_path.strip().strip('"'))
        if not os.path.isfile(candidate):
            raise FileNotFoundError(f"Blender executable not found: {candidate}")
        return candidate
    candidates = []
    env_path = os.environ.get("BLENDER_PATH")
    if env_path:
        candidates.append(os.path.expanduser(env_path.strip().strip('"')))
    which = shutil.which("blender")
    if which:
        candidates.append(which)
    if sys.platform == "win32":
        for root in (os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)"), os.environ.get("LOCALAPPDATA")):
            if not root:
                continue
            candidates.extend(sorted(glob.glob(os.path.join(root, "Blender Foundation", "Blender *", "blender.exe")), reverse=True))
            candidates.extend(sorted(glob.glob(os.path.join(root, "Programs", "Blender Foundation", "Blender *", "blender.exe")), reverse=True))
    elif sys.platform == "darwin":
        candidates.append("/Applications/Blender.app/Contents/MacOS/Blender")
        candidates.extend(sorted(glob.glob("/Applications/Blender*.app/Contents/MacOS/Blender"), reverse=True))
    else:
        candidates.extend(("/usr/bin/blender", "/usr/local/bin/blender", "/snap/bin/blender", "/var/lib/flatpak/exports/bin/org.blender.Blender"))
    for candidate in candidates:
        if candidate and os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError("Blender 4.3+ not found for Alembic export. Install Blender or set BLENDER_PATH / blender_path.")


def _hair_tube_strands(hair):
    verts = hair.vertices[0].detach().cpu().numpy().astype(np.float32)
    faces = hair.faces[0].detach().cpu().numpy()
    vertex_count = int(verts.shape[0])
    tri_count = int(faces.shape[0])
    numer = vertex_count - tri_count // 2
    if faces.shape[1] != 3 or tri_count % 2 or numer <= 0 or numer % 3 or vertex_count % numer:
        raise ValueError("SAFE-Hair ABC expects the strand tube MESH from SAFE-Hair Reconstruct or Attach Hair To Head, not a combined head+hair mesh.")
    strand_count = numer // 3
    point_count = vertex_count // numer
    if point_count < 2 or tri_count != 6 * strand_count * (point_count - 1):
        raise ValueError("SAFE-Hair ABC expects the strand tube MESH from SAFE-Hair Reconstruct or Attach Hair To Head, not a combined head+hair mesh.")
    return verts.reshape(strand_count, point_count, 3, 3).mean(axis=2)


class SAFEHairSaveAlembic(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SAFEHairSaveAlembic",
            display_name="SAFE-Hair Save Alembic (ABC)",
            category="SAFE-Hair",
            description="Write hair and optional guide/brow/lash strand MESHes as Alembic (.abc) Curves objects via headless Blender.",
            search_aliases=["alembic", "abc", "hair", "groom", "curves", "export", "guides", "brows", "lashes"],
            is_output_node=True,
            inputs=[
                io.Mesh.Input("hair", tooltip="MESH волос из SAFE-Hair Reconstruct или Attach Hair To Head (трубки прядей). Не подавайте объединённый меш голова+волосы."),
                io.String.Input("filename_prefix", default="3d/safehair", tooltip="Префикс пути .abc в папке output (например 3d/head_hair)."),
                io.Float.Input("radius_mm", default=0.08, min=0.0, max=100.0, step=0.01,
                               tooltip="Радиус кривых волос (SAFE_Hair) в мм (0.08 мм — реальная толщина волоса; 0.8 мм — как у трубок MESH)."),
                io.Float.Input("detail_radius_mm", default=0.05, min=0.0, max=100.0, step=0.01,
                               tooltip="Радиус кривых для guides / brows / lashes в мм."),
                io.Float.Input("scale", default=0.001, min=0.000001, max=1000.0, step=0.001,
                               tooltip="Масштаб из миллиметров в единицы файла: 0.001 — метры (Blender), 0.1 — сантиметры (как в игровом .hair.abc), 1.0 — миллиметры."),
                io.Combo.Input("up_axis", options=["Y-up", "Z-up"], default="Y-up",
                               tooltip="Оси координат в самом .abc: Y-up — стандартный Alembic (импорт в Blender совпадает с GLB); Z-up — как в приложенном игровом .hair.abc (Z вверх в файле, для движков с Z-up)."),
                io.String.Input("blender_path", default="",
                                tooltip="Путь к blender.exe (Blender 4.3+). Пусто — автоопределение: BLENDER_PATH, PATH, стандартные папки установки."),
                io.Mesh.Input("guides", optional=True, tooltip="Опционально: MESH guide-прядей (выход guides у SAFE-Hair Reconstruct, привязанный через Attach Hair To Head). Сохраняется объектом SAFE_Hair_guides."),
                io.Mesh.Input("brows", optional=True, tooltip="Опционально: MESH бровей (выход brows у GNM Generate Brows & Lashes). Сохраняется объектом GNM_Brows."),
                io.Mesh.Input("lashes", optional=True, tooltip="Опционально: MESH ресниц (выход lashes у GNM Generate Brows & Lashes). Сохраняется объектом GNM_Lashes."),
            ],
            outputs=[io.String.Output(display_name="abc_path", tooltip="Абсолютный путь к сохранённому .abc файлу.")],
        )

    @classmethod
    def execute(cls, hair, filename_prefix="3d/safehair", radius_mm=0.08, detail_radius_mm=0.05, scale=0.001,
                up_axis="Y-up", blender_path="", guides=None, brows=None, lashes=None):
        layers = [("SAFE_Hair", hair, radius_mm), ("SAFE_Hair_guides", guides, detail_radius_mm),
                  ("GNM_Brows", brows, detail_radius_mm), ("GNM_Lashes", lashes, detail_radius_mm)]
        layers = [(name, mesh, radius) for name, mesh, radius in layers if mesh is not None]
        arrays = {"names": np.array([name for name, _, _ in layers])}
        sizes = []
        for i, (name, mesh, radius) in enumerate(layers):
            abc_points = _hair_tube_strands(mesh) * float(scale)
            if up_axis == "Z-up":
                abc_points = np.stack([abc_points[..., 0], -abc_points[..., 2], abc_points[..., 1]], axis=-1)
            # Blender's Alembic exporter writes Z-up Blender points as Y-up: (x, y, z) -> (x, z, -y).
            points = np.ascontiguousarray(
                np.stack([abc_points[..., 0], -abc_points[..., 2], abc_points[..., 1]], axis=-1), dtype=np.float32)
            radii = np.full(points.shape[:2], max(float(radius), 0.0) * float(scale), dtype=np.float32)
            arrays[f"points_{i}"] = points
            arrays[f"radii_{i}"] = radii
            sizes.append(f"{name}: {points.shape[0]}x{points.shape[1]}")

        full_output_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory())
        os.makedirs(full_output_folder, exist_ok=True)
        out_file = f"{filename}_{counter:05}_.abc"
        out_path = os.path.join(full_output_folder, out_file)
        blender = _find_blender(blender_path)

        with tempfile.TemporaryDirectory(prefix="safehair_abc_") as tmp:
            data_path = os.path.join(tmp, "hair.npz")
            np.savez(data_path, **arrays)
            cmd = [
                blender, "--background", "--factory-startup", "--python-exit-code", "1",
                "--python", _BLENDER_EXPORT_SCRIPT, "--", data_path, out_path,
            ]
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                                      timeout=600, creationflags=flags)
            except subprocess.TimeoutExpired:
                if os.path.isfile(out_path):
                    os.remove(out_path)
                raise RuntimeError("Blender Alembic export timed out after 600 seconds") from None
        if proc.returncode != 0 or not os.path.isfile(out_path) or os.path.getsize(out_path) == 0:
            if os.path.isfile(out_path):
                os.remove(out_path)
            log = "\n".join((proc.stdout + "\n" + proc.stderr).strip().splitlines()[-15:])
            raise RuntimeError(f"Blender Alembic export failed (exit {proc.returncode}):\n{log}")

        return io.NodeOutput(out_path, ui=ui.PreviewText(f"Saved {out_file} ({', '.join(sizes)})"))


class SAFEHairExtension(ComfyExtension):
    @override
    async def get_node_list(self):
        return [SAFEHairLoader, SAFEHairReconstruct, SAFEHairSaveAlembic]


async def comfy_entrypoint():
    return SAFEHairExtension()
