"""Reusable inference service for the local web app and command-line tools."""
import colorsys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from torchvision import transforms
from torchvision.transforms.functional import to_pil_image

from models.hair_blend import composite_hair, feather_mask
from models.hair_segmentation import HairSegmentationUNet
from models.hairstyle_generator_v2 import HairstyleGeneratorV2


ROOT = Path(__file__).parent
STYLE_IDS = {"color": None, "build": 0, "hippie": 1}
HAIR_COLORS = {
    # target RGB, saturation, gamma, contrast, lift, highlight hue shift (degrees)
    "dark_brown": ((91, 54, 34), 0.58, 1.08, 1.20, -0.02, 3.0),
    "ash_brown": ((129, 119, 108), 0.31, 0.98, 1.22, 0.02, -5.0),
    "blonde": ((211, 174, 99), 0.40, 0.68, 1.45, 0.10, 7.0),
    "copper": ((190, 77, 40), 0.58, 0.94, 1.25, 0.01, 5.0),
    "burgundy": ((125, 39, 65), 0.55, 1.02, 1.22, -0.02, -4.0),
    "black": ((35, 33, 38), 0.12, 1.18, 1.16, -0.08, 1.0),
}


def recolor_hair(image, mask, color_name):
    """Dye only the hair mask while retaining strand texture and light/shadow."""
    if color_name not in HAIR_COLORS:
        raise ValueError("지원하는 머리색을 선택해 주세요.")

    rgb, target_saturation, gamma, contrast, lift, highlight_shift = HAIR_COLORS[color_name]
    target_hue = colorsys.rgb_to_hsv(*(channel / 255 for channel in rgb))[0] * 255

    hsv = np.asarray(image.convert("HSV"), dtype=np.float32).copy()
    value = hsv[:, :, 2] / 255.0
    # Keep each pixel's value detail: this carries the original hair strands,
    # shine, curls, and shadows through the color change.
    gamma_value = np.power(np.clip(value, 0, 1), gamma)
    dyed_value = np.clip((gamma_value - 0.45) * contrast + 0.48 + lift, 0, 1)
    hue_tone = (value - 0.5) * 2.0 * (highlight_shift / 360.0) * 255.0
    source_hue_delta = (hsv[:, :, 0] - target_hue + 127.5) % 255.0 - 127.5
    hsv[:, :, 0] = (target_hue + hue_tone + source_hue_delta * 0.22) % 255
    # Highlights lose a little saturation, like reflected light on real dyed hair.
    shine = np.clip((value - 0.45) / 0.55, 0, 1)
    hsv[:, :, 1] = np.clip(
        target_saturation * 255 * (1.0 - 0.22 * shine)
        + hsv[:, :, 1] * 0.30,
        0,
        255,
    )
    hsv[:, :, 2] = np.clip(dyed_value * 255, 0, 255)
    dyed = Image.fromarray(np.rint(hsv).astype(np.uint8), mode="HSV").convert("RGB")

    # A soft edge prevents a painted-on boundary around the hairline.
    alpha = mask.convert("L").filter(ImageFilter.GaussianBlur(radius=2.0))
    return Image.composite(dyed, image.convert("RGB"), alpha)


class HairstyleService:
    def __init__(self, gan_checkpoint=None, segmenter_checkpoint=None, image_size=256):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.image_size = image_size
        gan_checkpoint = Path(gan_checkpoint or ROOT / "checkpoints" / "hairstyle_gan_hair_only.pth")
        segmenter_checkpoint = Path(segmenter_checkpoint or ROOT / "models" / "hair_segmentation_v2.pth")
        if not segmenter_checkpoint.is_file():
            raise FileNotFoundError(f"Hair segmenter checkpoint not found: {segmenter_checkpoint}")

        segmenter_state = torch.load(segmenter_checkpoint, map_location=self.device, weights_only=True)
        self.segmenter = HairSegmentationUNet().to(self.device)
        self.segmenter.load_state_dict(segmenter_state)
        self.segmenter.eval()

        self.gan_checkpoint = gan_checkpoint
        self.generator = None
        print(f"헤어 분할 모델 준비 완료 · 색상 미리보기 사용 가능 · {self.device}", flush=True)

    def _load_generator(self):
        if self.generator is not None or not self.gan_checkpoint.is_file():
            return
        checkpoint = torch.load(self.gan_checkpoint, map_location=self.device, weights_only=False)
        self.generator = HairstyleGeneratorV2(num_styles=2).to(self.device)
        state = checkpoint["generator"] if isinstance(checkpoint, dict) and "generator" in checkpoint else checkpoint
        self.generator.load_state_dict(state)
        self.generator.eval()
        print("GAN 스타일 프리셋 준비 완료", flush=True)

    def transform(self, image, style="color", hair_color="dark_brown"):
        if style not in STYLE_IDS:
            raise ValueError("지원하지 않는 프리셋입니다.")
        if hair_color not in HAIR_COLORS:
            raise ValueError("지원하는 머리색을 선택해 주세요.")
        image = image.convert("RGB")

        segment_input = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
        ])(image).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            probability = torch.sigmoid(self.segmenter(segment_input))
            # 0.8 was too restrictive and often left real hair uncolored.
            mask = (probability >= 0.62).float()
        mask_image = to_pil_image(mask.squeeze(0).cpu()).resize(
            image.size, Image.Resampling.NEAREST
        )

        styled_hair = image
        if STYLE_IDS[style] is not None:
            self._load_generator()
        if self.generator is not None and STYLE_IDS[style] is not None:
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
            generated_hair = to_pil_image(generated.squeeze(0)).resize(
                image.size, Image.Resampling.BICUBIC
            )
            styled_hair = generated_hair

        styled_hair = recolor_hair(styled_hair, mask_image, hair_color)
        original_tensor = transforms.ToTensor()(image).unsqueeze(0)
        styled_tensor = transforms.ToTensor()(styled_hair).unsqueeze(0)
        full_mask = transforms.ToTensor()(mask_image).unsqueeze(0)
        alpha = feather_mask(full_mask, kernel_size=15, sigma=2.4)
        result = composite_hair(original_tensor, styled_tensor, alpha).clamp(0, 1)
        return mask_image, to_pil_image(result.squeeze(0))
