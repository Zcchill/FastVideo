# SPDX-License-Identifier: Apache-2.0
"""HPSv2 reward model for FastVideo RL training.

Wraps the HPSv2 scorer to work with video sequences [B, T, C, H, W].
For single-frame (T=1), extracts the frame and scores it directly.
"""

import os
from typing import Any

import torch
import torch.nn as nn

from fastvideo.logger import init_logger
from fastvideo.training.rl.rewards.base import BaseRewardModel

logger = init_logger(__name__)


class HPSv2RewardModel(BaseRewardModel):
    """HPSv2 (Human Preference Score v2) reward model.

    Uses the same HPSv2 scorer as DiffusionRL for exact alignment.
    Videos [B, T, C, H, W] → extract first frame → HPSv2 score.
    """

    def __init__(self, device: str = "cuda", model_path: str | None = None):
        super().__init__(model_path=model_path, device=device)
        self._scorer = None
        self._device = device

    def _ensure_scorer(self):
        if self._scorer is not None:
            return
        try:
            import hpsv2
            from hpsv2.src.open_clip import create_model_and_transforms, get_tokenizer
        except ImportError:
            raise ImportError("hpsv2 not installed. pip install hpsv2")

        model, preprocess_train, preprocess_val = create_model_and_transforms(
            'ViT-H-14',
            'laion2B-s32B-b79K',
            precision='amp',
            device=self._device,
            jit=False,
            force_quick_gelu=False,
            force_custom_text=False,
            force_patch_dropout=False,
            force_image_size=None,
            pretrained_image=False,
            image_mean=None,
            image_std=None,
            light_augmentation=True,
            aug_cfg={},
            output_dict=True,
            with_score_predictor=False,
            with_region_predictor=False
        )

        # Load HPSv2 checkpoint
        ckpt_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  '..', '..', '..', '..', 'hps_ckpt', 'open_clip_pytorch_model.bin')
        if not os.path.exists(ckpt_path):
            # Try common paths
            for candidate in [
                './hps_ckpt/open_clip_pytorch_model.bin',
                '/apdcephfs/private_mmaxzhou/video_rl/DiffusionRL/hps_ckpt/open_clip_pytorch_model.bin',
            ]:
                if os.path.exists(candidate):
                    ckpt_path = candidate
                    break

        checkpoint = torch.load(ckpt_path, map_location=self._device)
        # Handle both raw state_dict and wrapped {'state_dict': ...} formats
        if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
        else:
            model.load_state_dict(checkpoint)
        model = model.to(self._device)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        tokenizer = get_tokenizer('ViT-H-14')

        self._model = model
        self._preprocess = preprocess_val
        self._tokenizer = tokenizer
        logger.info("HPSv2 reward model loaded (device=%s)", self._device)

    def compute_reward(
        self,
        videos: torch.Tensor,  # [B, T, C, H, W] in [0, 1]
        prompts: list[str] | None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Compute HPSv2 reward for video frames."""
        self._ensure_scorer()

        B, T = videos.shape[0], videos.shape[1]
        # Take first frame for image-based HPS scoring
        images = videos[:, 0]  # [B, C, H, W] in [0, 1]

        # Convert to PIL and preprocess
        from torchvision.transforms.functional import to_pil_image
        rewards = []
        for i in range(B):
            img_pil = to_pil_image(images[i].clamp(0, 1).cpu())
            img_tensor = self._preprocess(img_pil).unsqueeze(0).to(self._device)

            prompt = prompts[i] if prompts else ""
            text_tokens = self._tokenizer([prompt]).to(self._device)

            with torch.no_grad():
                outputs = self._model(img_tensor, text_tokens)
                image_features = outputs["image_features"]
                text_features = outputs["text_features"]
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)
                score = (image_features * text_features).sum(dim=-1)
                rewards.append(score.item())

        return torch.tensor(rewards, device=self._device, dtype=torch.float32)
