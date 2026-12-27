import os

from aiohttp import web
from server import PromptServer

from .nodes import AttachHairToHead, GNMBlendShapeStudio, GNMExpressionSample, GNMGenerateBrowsLashes, GNMHeadFitImage, GNMHeadGenerate, GNMHeadLoad, GNMIdentitySample, MeshCombine

WEB_DIRECTORY = "./web"
_VENDOR_DIR = os.path.realpath(os.path.join(os.path.dirname(__file__), "web", "vendor"))


@PromptServer.instance.routes.get("/gnm_head_vendor/{tail:.*}")
async def _gnm_head_vendor(request):
    tail = request.match_info.get("tail", "")
    full = os.path.realpath(os.path.join(_VENDOR_DIR, *tail.split("/")))
    if not full.startswith(_VENDOR_DIR + os.sep) or not os.path.isfile(full):
        raise web.HTTPNotFound()
    with open(full, "rb") as f:
        return web.Response(body=f.read(), content_type="text/javascript",
                            headers={"Cache-Control": "public, max-age=3600"})

NODE_CLASS_MAPPINGS = {
    "GNMHeadLoad": GNMHeadLoad,
    "GNMHeadGenerate": GNMHeadGenerate,
    "GNMHeadFitImage": GNMHeadFitImage,
    "GNMExpressionSample": GNMExpressionSample,
    "GNMIdentitySample": GNMIdentitySample,
    "AttachHairToHead": AttachHairToHead,
    "GNMBlendShapeStudio": GNMBlendShapeStudio,
    "GNMGenerateBrowsLashes": GNMGenerateBrowsLashes,
    "MeshCombine": MeshCombine,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GNMHeadLoad": "GNM Head Load",
    "GNMHeadGenerate": "GNM Head Generate",
    "GNMHeadFitImage": "GNM Head Fit Image",
    "GNMExpressionSample": "GNM Expression Sample",
    "GNMIdentitySample": "GNM Identity Sample",
    "AttachHairToHead": "Attach Hair To Head",
    "GNMBlendShapeStudio": "GNM Blend Shape Studio",
    "GNMGenerateBrowsLashes": "GNM Generate Brows & Lashes",
    "MeshCombine": "Combine Meshes (MESH)",
}
