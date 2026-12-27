from .nodes import AttachHairToHead, GNMBlendShapeStudio, GNMExpressionSample, GNMHeadFitImage, GNMHeadGenerate, GNMHeadLoad, GNMIdentitySample, MeshCombine

WEB_DIRECTORY = "./web"

NODE_CLASS_MAPPINGS = {
    "GNMHeadLoad": GNMHeadLoad,
    "GNMHeadGenerate": GNMHeadGenerate,
    "GNMHeadFitImage": GNMHeadFitImage,
    "GNMExpressionSample": GNMExpressionSample,
    "GNMIdentitySample": GNMIdentitySample,
    "AttachHairToHead": AttachHairToHead,
    "GNMBlendShapeStudio": GNMBlendShapeStudio,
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
    "MeshCombine": "Combine Meshes (MESH)",
}
