"""
HuggingFace Gradio API — Virtual Try-On Inference
===================================================
Uses the publicly hosted IDM-VTON Space on HuggingFace.
This runs on HF's GPU servers — no local GPU required!

Space URL: https://huggingface.co/spaces/yisol/IDM-VTON
We call it via the `gradio_client` library which communicates
with the Space's Gradio API.

This replaces the local IDM-VTON inference for machines
without a 16GB+ VRAM GPU (like GTX 1650 with 4GB).
"""
import os
import uuid
import tempfile
import requests
from PIL import Image
import io
from typing import Optional


class HuggingFaceVTON:
    """
    Wraps the IDM-VTON HuggingFace Space via Gradio client.
    Falls back gracefully if the Space is busy or unavailable.
    """

    SPACE_ID = "yisol/IDM-VTON"

    def __init__(self, hf_token: Optional[str] = None):
        self.hf_token = hf_token or os.getenv("HF_TOKEN", "")
        self.client = self._create_client()

    def _create_client(self):
        try:
            from gradio_client import Client
            if self.hf_token:
                client = Client(self.SPACE_ID, hf_token=self.hf_token)
            else:
                client = Client(self.SPACE_ID)
            print(f"✅ Connected to HuggingFace Space: {self.SPACE_ID}")
            return client
        except Exception as e:
            print(f"⚠️  Could not connect to HF Space: {e}")
            return None

    def _image_to_tempfile(self, image: Image.Image, suffix: str = ".png") -> str:
        """Saves a PIL image to a temp file and returns the path."""
        tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
        image.save(tmp.name, format="PNG")
        return tmp.name

    def generate(
        self,
        person_image: Image.Image,
        garment_image: Image.Image,
        face_image: Optional[Image.Image] = None,
        garment_description: str = "a garment",
        use_auto_mask: bool = True,
        use_auto_crop: bool = True,
        denoise_steps: int = 30,
        seed: int = 42,
        user_height_cm: Optional[float] = None,
        user_weight_kg: Optional[float] = None,
    ) -> Image.Image:
        """
        Sends person + garment images to IDM-VTON HuggingFace Space
        and returns the try-on result as a PIL Image.

        Args:
            person_image:       PIL image of the person (any size)
            garment_image:      PIL image of the garment flat-lay
            face_image:         Optional PIL image for explicit face features
            garment_description: Short text description of the garment
            use_auto_mask:      Let IDM-VTON auto-generate the agnostic mask
            use_auto_crop:      Auto-crop the person image for better results
            denoise_steps:      Diffusion denoising steps (20-40 is fast+quality)
            seed:               Random seed for reproducibility
            user_height_cm:     Optional height for size-aware prompt modification
            user_weight_kg:     Optional weight for BMI-based prompt modification

        Returns:
            PIL.Image: The try-on result image
        """
        if self.client is None:
            raise RuntimeError(
                "HuggingFace Space client not initialised. "
                "Check your HF_TOKEN in .env and network connectivity."
            )

        # ── Smart Fit: modify description based on BMI ─────────────────────────
        if user_height_cm and user_weight_kg:
            bmi = user_weight_kg / ((user_height_cm / 100) ** 2)
            if bmi < 18.5:
                garment_description += ", slim fit"
            elif bmi < 25:
                garment_description += ", regular fit"
            elif bmi < 30:
                garment_description += ", relaxed fit"
            else:
                garment_description += ", relaxed fit with stretch"

        # ── Save images to temp files ──────────────────────────────────────────
        person_path  = self._image_to_tempfile(person_image)
        garment_path = self._image_to_tempfile(garment_image)

        try:
            print(f"[HF VTON] Sending request to {self.SPACE_ID}...")

            # Call the IDM-VTON Gradio Space API
            # The Space has a specific API signature — check /api via gradio_client
            result = self.client.predict(
                dict({"background": person_path,  "layers": [], "composite": None}),
                dict({"background": garment_path, "layers": [], "composite": None}),
                garment_description,    # garment description text
                use_auto_mask,          # is_checked (use auto mask)
                use_auto_crop,          # is_checked_crop
                denoise_steps,          # denoise steps
                seed,                   # random seed
                api_name="/tryon"
            )

            print(f"[HF VTON] Result received: {result}")

            # Result is a tuple — first element is the output image path
            if isinstance(result, (list, tuple)):
                output_path = result[0]
                if isinstance(output_path, dict):
                    output_path = output_path.get("image", output_path.get("path", ""))
                return Image.open(output_path).convert("RGB")
            elif isinstance(result, str):
                return Image.open(result).convert("RGB")
            else:
                raise RuntimeError(f"Unexpected result type from HF Space: {type(result)}")

        finally:
            # Clean up temp files
            for path in [person_path, garment_path]:
                try:
                    os.unlink(path)
                except Exception:
                    pass

    def is_available(self) -> bool:
        """Checks if the HF Space is reachable."""
        return self.client is not None


class MockVTON:
    """
    Development fallback when HF Space is unavailable or during testing.
    Returns a blended composite of person + garment for UI testing
    without requiring any AI model.
    """

    def generate(
        self,
        person_image: Image.Image,
        garment_image: Image.Image,
        **kwargs,
    ) -> Image.Image:
        """
        Creates a simple visual mock by overlaying garment on person.
        FOR DEVELOPMENT/TESTING ONLY — not a real try-on.
        """
        print("[MOCK VTON] Using mock generator — HF Space unavailable")

        # Resize both to same size
        size = (768, 1024)
        person_resized  = person_image.resize(size, Image.LANCZOS)
        garment_resized = garment_image.resize(size, Image.LANCZOS).convert("RGBA")

        # Blend garment onto person with 60% opacity for visual demo
        garment_resized.putalpha(150)  # 150/255 ≈ 60% opacity
        result = person_resized.convert("RGBA")
        result = Image.alpha_composite(result, garment_resized)
        return result.convert("RGB")
