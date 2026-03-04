"""
Step D: 360° Video Generation with Stable Video Diffusion XT (SVD-XT)
Converts the static 1024×1024 try-on PNG into a smooth 360° rotation video.

How SVD-XT Works:
─────────────────────────────────────────────────────────────────────────────
SVD-XT is a video diffusion model conditioned on:
  1. A single reference frame (our try-on PNG)
  2. A motion_bucket_id (integer ∈ [1, 255]) — controls total motion magnitude.
     Low value (1–30) = subtle breathing / swaying motion.
     High value (100+) = large motion (full turn, walks, jumps).
  3. fps = frames per second for temporal embedding (affects perceived speed).

The model generates N=25 frames auto-regressively in 3D attention space,
ensuring temporal consistency: each frame's features attend to all previous
frame features (not just the last), preventing frame-to-frame flickering.

For our 360° rotation use case:
  - We set motion_bucket_id = 127 (medium-high motion for a slow rotation)
  - We generate 25 frames @ 6fps → 4.1 seconds of rotation
  - FFmpeg stitches frames into an H.264 MP4

Post-processing with FFmpeg:
  ffmpeg -r {fps} -i frame_%04d.png -vcodec libx264 -crf 18 -pix_fmt yuv420p output.mp4
  
  -crf 18 = Constant Rate Factor (18/51 scale), very high quality, visually lossless.
─────────────────────────────────────────────────────────────────────────────
"""
import torch
import numpy as np
from PIL import Image
from pathlib import Path
import subprocess
import tempfile
import os
import uuid


class SVDVideoGenerator:
    """
    Wraps the Stable Video Diffusion XT pipeline to generate smooth
    360° rotation animations from a single try-on result image.
    """

    def __init__(self, model_path: str, device: str = "cuda"):
        self.device = device
        self.pipe = self._load_pipeline(model_path)

    def _load_pipeline(self, model_path: str):
        from diffusers import StableVideoDiffusionPipeline

        pipe = StableVideoDiffusionPipeline.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            variant="fp16",
        ).to(self.device)

        # Reduce VRAM usage — critical for consumer GPUs (e.g., RTX 3090 24GB)
        pipe.enable_model_cpu_offload()
        pipe.unet.enable_forward_chunking()
        return pipe

    def generate_frames(
        self,
        tryon_image: Image.Image,
        num_frames: int = 25,
        motion_bucket_id: int = 127,
        fps: int = 6,
        decode_chunk_size: int = 8,
        seed: int = 42,
    ) -> list[Image.Image]:
        """
        Generates N animation frames from a single try-on result image.

        Args:
            tryon_image:      1024×1024 PIL image of the try-on result.
            num_frames:       Number of video frames to generate (default=25).
            motion_bucket_id: Controls motion magnitude (1-255).
                              127 = medium rotation; 200 = fast full turn.
            fps:              Temporal fps embedding (controls perceived speed).
            decode_chunk_size: Frames decoded simultaneously in the VAE decoder.
                              Reduce if OOM errors occur.
            seed:             Reproducibility seed.

        Returns:
            List of PIL.Image frames of length num_frames.
        """
        generator = torch.Generator(device=self.device).manual_seed(seed)

        # SVD-XT expects 1024×576 (landscape) or 576×1024 (portrait) input
        input_image = tryon_image.resize((576, 1024), Image.LANCZOS)

        with torch.autocast(device_type="cuda", dtype=torch.float16):
            output = self.pipe(
                image=input_image,
                num_frames=num_frames,
                motion_bucket_id=motion_bucket_id,
                fps=fps,
                decode_chunk_size=decode_chunk_size,
                generator=generator,
            )

        return output.frames[0]   # List of PIL images

    def frames_to_mp4(
        self,
        frames: list[Image.Image],
        fps: int = 6,
        output_path: str = None,
        crf: int = 18,
    ) -> str:
        """
        Stitches generated PIL frames into an MP4 using FFmpeg.

        Args:
            frames:      List of PIL images (the SVD output).
            fps:         Output video frames-per-second.
            output_path: Optional target MP4 path. Defaults to a temp file.
            crf:         Constant Rate Factor for H.264 encoder (0=lossless, 51=worst).
                         18 = visually lossless, standard for high-quality web video.

        Returns:
            str: Path to the generated MP4 file.
        """
        if output_path is None:
            output_path = os.path.join(tempfile.gettempdir(), f"{uuid.uuid4().hex}.mp4")

        with tempfile.TemporaryDirectory() as tmpdir:
            # ── 1. Save individual frames as numbered PNGs ─────────────────────
            for i, frame in enumerate(frames):
                frame.save(os.path.join(tmpdir, f"frame_{i:04d}.png"))

            # ── 2. Run FFmpeg to encode frames → MP4 ──────────────────────────
            ffmpeg_cmd = [
                "ffmpeg", "-y",
                "-r", str(fps),
                "-i", os.path.join(tmpdir, "frame_%04d.png"),
                "-vcodec", "libx264",
                "-crf", str(crf),
                "-pix_fmt", "yuv420p",   # Required for browser compatibility
                "-movflags", "+faststart",  # Allows streaming before full download
                output_path,
            ]
            result = subprocess.run(ffmpeg_cmd, capture_output=True, text=True)

            if result.returncode != 0:
                raise RuntimeError(
                    f"FFmpeg failed:\nSTDOUT: {result.stdout}\nSTDERR: {result.stderr}"
                )

        return output_path

    def generate_rotation_video(
        self,
        tryon_image: Image.Image,
        motion_bucket_id: int = 127,
        num_frames: int = 25,
        fps: int = 6,
    ) -> str:
        """
        Convenience method: end-to-end from try-on image → MP4 path.
        Returns the temporary path to the generated .mp4 file.
        """
        frames = self.generate_frames(
            tryon_image=tryon_image,
            num_frames=num_frames,
            motion_bucket_id=motion_bucket_id,
            fps=fps,
        )
        return self.frames_to_mp4(frames=frames, fps=fps)
