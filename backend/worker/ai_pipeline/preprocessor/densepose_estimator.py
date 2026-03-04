"""
Step B: DensePose Estimator
DensePose maps every pixel of a human body to a 3D surface coordinate (UV map)
on the SMPL body model.

Mathematical Basis:
─────────────────────────────────────────────────────────────────────────────
DensePose outputs, for each detected person:
  - I (body part index map): I(x,y) ∈ {1,...,24} — which body part the pixel belongs to.
    (1=Torso, 2=Right Hand, 3=Left Hand, 4=Left Foot, ... 24=Right Lower Leg)
  - U (horizontal UV coordinate): U(x,y) ∈ [0.0, 1.0]
  - V (vertical UV coordinate):   V(x,y) ∈ [0.0, 1.0]

Together (I, U, V) define a unique coordinate on the SMPL 3D model surface.
This allows the VTON model to "know" the 3D geometry of the body, not just pixels.

The UV map is used by IDM-VTON's cross-attention decoder to correctly "wrap"
the 2D garment texture onto the 3D body surface with proper perspective foreshortening.
─────────────────────────────────────────────────────────────────────────────
"""
import numpy as np
from PIL import Image
import requests
import io


class DensePoseEstimator:
    """
    Runs DensePose (Detectron2-based) on a person image to produce
    a dense UV map for 3D-aware garment warping.
    """

    def __init__(self, config_path: str, weights_path: str, device: str = "cuda"):
        self.device = device
        self.predictor = self._load_predictor(config_path, weights_path)

    def _load_predictor(self, config_path: str, weights_path: str):
        """
        Initialises Detectron2 DefaultPredictor for DensePose.
        """
        from detectron2.config import get_cfg
        from detectron2.engine import DefaultPredictor
        from densepose import add_densepose_config

        cfg = get_cfg()
        add_densepose_config(cfg)
        cfg.merge_from_file(config_path)
        cfg.MODEL.WEIGHTS = weights_path
        cfg.MODEL.DEVICE = self.device
        cfg.freeze()
        return DefaultPredictor(cfg)

    def estimate(self, image: Image.Image) -> np.ndarray:
        """
        Runs DensePose inference on a PIL image.

        Returns:
            densepose_rgb (np.ndarray): Shape (H, W, 3), an RGB visualization of
                the IUV map suitable for direct use as a conditioning tensor.
                Channel 0 = I (body part), Channel 1 = U, Channel 2 = V.
        """
        import cv2
        from densepose.vis.extractor import DensePoseResultExtractor
        from densepose.vis.densepose_results import DensePoseResultsFineSegmentationVisualizer

        img_np = np.array(image)[:, :, ::-1]  # PIL RGB → OpenCV BGR
        outputs = self.predictor(img_np)
        instances = outputs["instances"]

        H, W = img_np.shape[:2]
        densepose_rgb = np.zeros((H, W, 3), dtype=np.uint8)

        if not instances.has("pred_densepose"):
            return densepose_rgb  # Return blank if no person detected

        # Extract the first detected person's dense IUV results
        densepose_result = instances.pred_densepose[0]
        bbox = instances.pred_boxes.tensor[0].cpu().numpy().astype(int)
        x1, y1, x2, y2 = bbox

        # IUV tensors are in the bounding box coordinate space; we map them back to image space
        iuv = densepose_result.labels.cpu().numpy()   # (H_box, W_box)
        u   = densepose_result.uv[0].cpu().numpy()    # (H_box, W_box), range [0,1]
        v   = densepose_result.uv[1].cpu().numpy()    # (H_box, W_box), range [0,1]

        # Scale U, V to [0, 255] for 8-bit channel storage
        h_box = y2 - y1
        w_box = x2 - x1
        iuv_full = np.stack([iuv, (u * 255).astype(np.uint8), (v * 255).astype(np.uint8)], axis=-1)
        densepose_rgb[y1:y2, x1:x2] = iuv_full[:h_box, :w_box]

        return densepose_rgb

    @staticmethod
    def download_and_estimate_from_url(
        url: str, config_path: str, weights_path: str
    ) -> tuple[np.ndarray, Image.Image]:
        """Downloads person image from S3 URL, returns DensePose IUV map + original image."""
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        image = Image.open(io.BytesIO(response.content)).convert("RGB")
        estimator = DensePoseEstimator(config_path=config_path, weights_path=weights_path)
        return estimator.estimate(image), image
