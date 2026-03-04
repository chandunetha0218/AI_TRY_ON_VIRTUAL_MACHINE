"""
Step B: Human Parsing Module (SCHP - Self-Correction for Human Parsing)
Generates a pixel-wise semantic segmentation map from a person image.

Mathematical basis:
  The SCHP model outputs a categorical label map S ∈ {0, 1, ..., C-1}^(H×W)
  where C=20 classes (ATR dataset standard):
    0=Background, 1=Hat, 4=Upper-clothes, 5=Skirt, 6=Pants,
    14=Left-arm, 15=Right-arm, 16=Left-leg, 17=Right-leg, etc.
"""
import numpy as np
from PIL import Image
import requests
import io
import torch


# ATR Dataset class indices (20-class partition used by SCHP)
ATR_CLASSES = {
    "background": 0,
    "hat": 1,
    "hair": 2,
    "sunglasses": 3,
    "upper_clothes": 4,
    "skirt": 5,
    "pants": 6,
    "dress": 7,
    "belt": 8,
    "left_shoe": 9,
    "right_shoe": 10,
    "head": 11,
    "left_leg": 12,
    "right_leg": 13,
    "left_arm": 14,
    "right_arm": 15,
    "bag": 16,
    "scarf": 17,
    "torso_skin": 18,
}

# Class indices that constitute "upper body clothing area" to be masked out
UPPER_BODY_CLASSES = [
    ATR_CLASSES["upper_clothes"],
    ATR_CLASSES["dress"],
    ATR_CLASSES["belt"],
    ATR_CLASSES["left_arm"],
    ATR_CLASSES["right_arm"],
]


class HumanParser:
    """
    Loads a pre-trained SCHP model and runs inference to generate
    a semantic parse map for a given person image.
    """

    def __init__(self, model_path: str, device: str = "cuda"):
        self.device = device
        self.model = self._load_model(model_path)
        self.model.eval()

    def _load_model(self, model_path: str):
        """
        Loads the SCHP model weights from the specified path.
        SCHP uses a CE2P backbone with a self-correction feedback loop.
        """
        from networks.AugmentCE2P import resnet101
        model = resnet101(num_classes=len(ATR_CLASSES), pretrained=None)
        state_dict = torch.load(model_path, map_location=self.device)
        model.load_state_dict(state_dict["state_dict"], strict=False)
        return model.to(self.device)

    def parse(self, image: Image.Image) -> np.ndarray:
        """
        Runs semantic human parsing on a PIL image.

        Args:
            image: PIL.Image in RGB mode at any resolution.

        Returns:
            parse_map: np.ndarray of shape (H, W) with integer class labels.
        """
        from utils.transforms import get_affine_transform
        import torchvision.transforms as T

        # Resize to SCHP expected input: 512×512
        img_resized = image.resize((512, 512), Image.LANCZOS)
        transform = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[0.406, 0.456, 0.485], std=[0.225, 0.224, 0.229]),
        ])
        tensor = transform(img_resized).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(tensor)
            # outputs is a tuple; final output is the refined segmentation logits
            parse_logits = outputs[-1]

        # Argmax over class dimension C to get categorical map: (1, C, H, W) → (H, W)
        parse_map = parse_logits[0].argmax(dim=0).cpu().numpy().astype(np.uint8)
        return parse_map

    @staticmethod
    def download_and_parse_from_url(url: str, model_path: str) -> np.ndarray:
        """Convenience method: download image from S3 URL, then parse."""
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        image = Image.open(io.BytesIO(response.content)).convert("RGB")
        parser = HumanParser(model_path=model_path)
        return parser.parse(image), image
