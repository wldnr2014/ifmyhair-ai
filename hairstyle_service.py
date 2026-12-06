"""Reusable inference service for the local web app and command-line tools."""
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms.functional import to_pil_image

from models.hair_blend import composite_hair, feather_mask
from models.hair_segmentation import HairSegmentationUNet
from models.hairstyle_generator_v2 import HairstyleGeneratorV2


ROOT = Path(__file__).parent
STYLE_IDS = {"build": 0, "hippie": 1}


class HairstyleService:
    def __init__(self, gan_checkpoint=None, segmenter_checkpoint=None, image_size=256):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.image_size = image_size
        gan_checkpoint = Path(gan_checkpoint or ROOT / "checkpoints" / "hairstyle_gan_hair_only.pth")
        segmenter_checkpoint = Path(segmenter_checkpoint or ROOT / "models" / "hair_segmentation_v2.pth")
        if not gan_checkpoint.is_file():
            raise FileNotFoundError(f"GAN checkpoint not found: {gan_checkpoint}")
        if not segmenter_checkpoint.is_file():
            raise FileNotFoundError(f"Hair segmenter checkpoint not found: {segmenter_checkpoint}")

        segmenter_state = torch.load(segmenter_checkpoint, map_location=self.device, weights_only=True)
        self.segmenter = HairSegmentationUNet().to(self.device)
        self.segmenter.load_state_dict(segmenter_state)
        self.segmenter.eval()

        checkpoint = torch.load(gan_checkpoint, map_location=self.device, weights_only=False)
        self.generator = HairstyleGeneratorV2(num_styles=2).to(self.device)
        state = checkpoint["generator"] if isinstance(checkpoint, dict) and "generator" in checkpoint else checkpoint
        self.generator.load_state_dict(state)
        self.generator.eval()

        print(f"헤어스타일 모델 준비 완료 · {self.device}", flush=True)

    def transform(self, image, style):
        if style not in STYLE_IDS:
            raise ValueError("style must be 'build' or 'hippie'")
        image = image.convert("RGB")

        segment_input = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
        ])(image).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            probability = torch.sigmoid(self.segmenter(segment_input))
            mask = (probability >= 0.8).float()
        mask_image = to_pil_image(mask.squeeze(0).cpu()).resize(
            image.size, Image.Resampling.NEAREST
        )

        model_input = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3),
        ])(image).unsqueeze(0).to(self.device)
        model_mask = transforms.ToTensor()(
            mask_image.resize((self.image_size, self.image_size), Image.Resampling.NEAREST)
        ).unsqueeze(0).to(self.device)
        style_id = torch.tensor([STYLE_IDS[style]], dtype=torch.long, device=self.device)
        with torch.inference_mode():
            generated = self.generator(model_input, model_mask, style_id)
            generated = (generated * 0.5 + 0.5).clamp(0, 1).cpu()

        styled_hair = to_pil_image(generated.squeeze(0)).resize(
            image.size, Image.Resampling.BICUBIC
        )
        original_tensor = transforms.ToTensor()(image).unsqueeze(0)
        styled_tensor = transforms.ToTensor()(styled_hair).unsqueeze(0)
        full_mask = transforms.ToTensor()(mask_image).unsqueeze(0)
        alpha = feather_mask(full_mask, kernel_size=15, sigma=2.4)
        result = composite_hair(original_tensor, styled_tensor, alpha).clamp(0, 1)
        return mask_image, to_pil_image(result.squeeze(0))
