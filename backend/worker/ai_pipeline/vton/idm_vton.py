"""
Step C: IDM-VTON Inference Engine
The heart of the system. Runs the generative diffusion model to produce
a photo-realistic try-on result.

Architecture: IDM-VTON (In-painting Diffusion Model for Virtual Try-On)
  - Built on Stable Diffusion v1.5 (UNet2DConditionModel backbone)
  - Two specialized encoders:
    (a) GarmentNet: Encodes garment texture features from the flat-lay image.
        These features are injected into the UNet decoder via cross-attention.
    (b) TryonNet: The main denoising UNet that receives:
        - Noisy latent of the agnostic image
        - DensePose IUV map (as additional conditioning channels)
        - GarmentNet's cross-attention key-value pairs

Cross-Attention Mechanism (the core "magic"):
─────────────────────────────────────────────────────────────────────────────
For each decoder layer L in TryonNet:
  Q = W_q(z_L)              ← Query = current denoised latent features
  K = W_k(g)                ← Key   = garment texture features from GarmentNet
  V = W_v(g)                ← Value = garment texture features from GarmentNet

  attention = softmax(QKᵀ / √d_k) · V

Where d_k is the key dimension. This operation causes the decoder to "look at"
the garment texture pattern when deciding what to paint on each body surface
pixel — enabling silk vs denim, woven vs knit patterns to transfer correctly.
─────────────────────────────────────────────────────────────────────────────
"""
import torch
import numpy as np
from PIL import Image
from typing import Optional


class IDMVTONInference:
    """
    Wraps the IDM-VTON pipeline for try-on image generation.
    """

    def __init__(self, model_path: str, device: str = "cuda"):
        self.device = device
        self.pipe = self._load_pipeline(model_path)

    def _load_pipeline(self, model_path: str):
        """
        Loads the IDM-VTON diffusers pipeline from local model weights.
        IDM-VTON is distributed as a HuggingFace-compatible diffusers pipeline.
        """
        from diffusers import StableDiffusionInpaintPipeline
        from src.tryon_pipeline import StableDiffusionXLInpaintPipeline as TryOnPipeline

        pipe = TryOnPipeline.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            use_safetensors=True,
        ).to(self.device)

        # Enable memory efficient attention (flash attention v2) on Ampere+ GPUs
        pipe.enable_xformers_memory_efficient_attention()
        return pipe

    def generate(
        self,
        person_image: Image.Image,          # Original RGB person photo
        garment_image: Image.Image,         # Flat-lay garment RGB image
        agnostic_image: Image.Image,        # Pre-processed agnostic image (gray hole)
        agnostic_mask: Image.Image,         # Binary mask (255=hole region)
        densepose_map: np.ndarray,          # IUV numpy array (H, W, 3)
        prompt: str = "A person trying on clothes, ultra high quality, 8K, photorealistic",
        negative_prompt: str = "deformed, ugly, blurry, low quality, cartoon, drawing",
        num_inference_steps: int = 30,
        guidance_scale: float = 2.0,
        seed: int = 42,
    ) -> Image.Image:
        """
        Runs the full IDM-VTON diffusion inference pipeline.

        Args:
            person_image:      Original person photo (used for reference.
            garment_image:     Target garment (flat-lay product photo).
            agnostic_image:    Gray-filled agnostic version (Step B output).
            agnostic_mask:     Binary hole mask (Step B output).
            densepose_map:     IUV body surface map (Step B DensePose output).
            prompt:            Positive text conditioning prompt.
            negative_prompt:   Negative text conditioning for CFG.
            num_inference_steps: Denoising steps (30 is quality/speed sweet-spot).
            guidance_scale:    Classifier-Free Guidance (CFG) scale.
                               2.0 is low — IDM-VTON uses image conditioning primarily.
            seed:              RNG seed for reproducibility.

        Returns:
            PIL.Image: 1024×1024 try-on result image.
        """
        generator = torch.Generator(device=self.device).manual_seed(seed)

        # Resize all inputs to 1024×1024 (IDM-VTON's native resolution)
        target_size = (1024, 1024)
        person_image    = person_image.resize(target_size, Image.LANCZOS)
        garment_image   = garment_image.resize(target_size, Image.LANCZOS)
        agnostic_image  = agnostic_image.resize(target_size, Image.LANCZOS)
        agnostic_mask   = agnostic_mask.resize(target_size, Image.NEAREST)

        densepose_pil = Image.fromarray(densepose_map).resize(target_size, Image.NEAREST)

        with torch.autocast(device_type="cuda", dtype=torch.float16):
            output = self.pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                image=agnostic_image,
                mask_image=agnostic_mask,
                garment_image=garment_image,
                densepose_image=densepose_pil,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                generator=generator,
                height=1024,
                width=1024,
            )

        return output.images[0]

    def generate_with_size_adjustment(
        self,
        person_image: Image.Image,
        garment_image: Image.Image,
        agnostic_image: Image.Image,
        agnostic_mask: Image.Image,
        densepose_map: np.ndarray,
        user_height_cm: Optional[float] = None,
        user_weight_kg: Optional[float] = None,
        **kwargs,
    ) -> Image.Image:
        """
        Extended generation with size-aware prompt engineering.
        
        If the user provides height/weight, we compute BMI to generate a
        more accurate size-description prompt that biases the model's attention
        toward appropriate fabric stretch and drape characteristics.

        BMI = weight(kg) / height(m)²
        """
        prompt_suffix = ""
        if user_height_cm and user_weight_kg:
            height_m = user_height_cm / 100.0
            bmi = user_weight_kg / (height_m ** 2)

            if bmi < 18.5:
                prompt_suffix = ", slim fit, garment hanging naturally"
            elif 18.5 <= bmi < 25.0:
                prompt_suffix = ", regular fit, garment draping naturally"
            elif 25.0 <= bmi < 30.0:
                prompt_suffix = ", relaxed fit, garment with slight stretch"
            else:
                prompt_suffix = ", relaxed fit, garment fabric naturally stretched"

        base_prompt = kwargs.pop("prompt",
            "A person trying on clothes, ultra high quality, 8K, photorealistic")
        kwargs["prompt"] = base_prompt + prompt_suffix

        return self.generate(
            person_image=person_image,
            garment_image=garment_image,
            agnostic_image=agnostic_image,
            agnostic_mask=agnostic_mask,
            densepose_map=densepose_map,
            **kwargs,
        )
