import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms.functional import to_pil_image

from models.hair_blend import composite_hair, feather_mask
from models.hair_segmentation import HairSegmentationUNet
from models.hairstyle_generator_v2 import HairstyleGeneratorV2


BASE_DIR = Path(__file__).parent
STYLE_TO_ID = {"빌드": 0, "히피": 1, "build": 0, "hippie": 1}
ID_TO_STYLE = {0: "빌드", 1: "히피"}


def parse_args():
    parser = argparse.ArgumentParser(description="얼굴은 두고 머리카락 스타일만 바꿉니다.")
    parser.add_argument("--image", type=str, default="", help="입력 사진 경로")
    parser.add_argument("--mask", type=str, default="", help="있으면 이 마스크를 쓰고, 없으면 세그멘테이션")
    parser.add_argument("--style", type=str, default="히피", help="빌드 또는 히피")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(BASE_DIR / "checkpoints" / "hairstyle_gan_hair_only.pth"),
    )
    parser.add_argument(
        "--seg-checkpoint",
        type=str,
        default=str(BASE_DIR / "models" / "hair_segmentation_v2.pth"),
    )
    parser.add_argument("--output", type=str, default="")
    parser.add_argument("--gan-size", type=int, default=256)
    parser.add_argument("--seg-size", type=int, default=256)
    return parser.parse_args()


def load_rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def predict_hair_mask(image, model, device, size, threshold=0.8):
    resized = image.resize((size, size), Image.Resampling.BILINEAR)
    tensor = transforms.ToTensor()(resized).unsqueeze(0).to(device)
    with torch.no_grad():
        probability = torch.sigmoid(model(tensor))
        mask = (probability >= threshold).float()
    mask_image = to_pil_image(mask.squeeze().cpu())
    return mask_image.resize(image.size, Image.Resampling.NEAREST)


def tensor_from_image(image, size, normalize):
    ops = [transforms.Resize((size, size)), transforms.ToTensor()]
    if normalize:
        ops.append(transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]))
    return transforms.Compose(ops)(image).unsqueeze(0)


def denormalize(tensor):
    return (tensor * 0.5 + 0.5).clamp(0, 1)


def pick_demo_image():
    split = BASE_DIR / "dataset" / "hairstyle" / "splits_v2" / "test.jsonl"
    if not split.exists():
        split = BASE_DIR / "dataset" / "hairstyle" / "splits_v2" / "train.jsonl"
    with open(split, "r", encoding="utf-8") as handle:
        for line in handle:
            item = __import__("json").loads(line)
            if item.get("basestyle") in STYLE_TO_ID and Path(item["image"]).exists():
                return Path(item["image"]), item.get("basestyle"), Path(item["mask"])
    raise FileNotFoundError("데모에 쓸 사진을 찾지 못했습니다.")


def resolve_checkpoint(path):
    path = Path(path)
    if path.exists():
        return path
    fallbacks = [
        BASE_DIR / "checkpoints" / "hairstyle_gan_v2_500step.pth",
        BASE_DIR / "checkpoints" / "hairstyle_gan_v2_pilot.pth",
    ]
    for candidate in fallbacks:
        if candidate.exists():
            print("지정 체크포인트가 없어 대체 사용:", candidate)
            return candidate
    raise FileNotFoundError("GAN 체크포인트를 찾을 수 없습니다.")


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    style_key = args.style.strip().lower()
    if style_key not in STYLE_TO_ID:
        raise ValueError("style은 빌드 또는 히피여야 합니다.")
    target_style_id = STYLE_TO_ID[style_key]
    target_name = ID_TO_STYLE[target_style_id]

    if args.image:
        image_path = Path(args.image)
        source_style = None
        demo_mask_path = None
    else:
        image_path, source_style, demo_mask_path = pick_demo_image()
        print("데모 이미지:", image_path, "원래 스타일:", source_style)

    original = load_rgb(image_path)

    if args.mask:
        mask_image = Image.open(args.mask).convert("L").resize(original.size, Image.Resampling.NEAREST)
    elif demo_mask_path is not None and demo_mask_path.is_file():
        mask_image = Image.open(demo_mask_path).convert("L").resize(original.size, Image.Resampling.NEAREST)
    else:
        segmenter = HairSegmentationUNet().to(device)
        segmenter.load_state_dict(torch.load(args.seg_checkpoint, map_location=device))
        segmenter.eval()
        mask_image = predict_hair_mask(original, segmenter, device, args.seg_size)

    checkpoint_path = resolve_checkpoint(args.checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    generator = HairstyleGeneratorV2(num_styles=2).to(device)
    generator.load_state_dict(checkpoint["generator"] if isinstance(checkpoint, dict) and "generator" in checkpoint else checkpoint)
    generator.eval()

    image_tensor = tensor_from_image(original, args.gan_size, normalize=True).to(device)
    mask_resized = mask_image.resize((args.gan_size, args.gan_size), Image.Resampling.NEAREST)
    mask_tensor = transforms.ToTensor()(mask_resized).unsqueeze(0).to(device)
    style_tensor = torch.tensor([target_style_id], dtype=torch.long, device=device)

    with torch.no_grad():
        generated = generator(image_tensor, mask_tensor, style_tensor)
        generated = denormalize(generated).cpu()
        original_small = denormalize(image_tensor).cpu()
        mask_small = mask_tensor.cpu()

    generated_image = to_pil_image(generated.squeeze(0)).resize(original.size, Image.Resampling.BICUBIC)
    mask_full = transforms.ToTensor()(mask_image.resize(original.size, Image.Resampling.BILINEAR)).unsqueeze(0)
    original_tensor = transforms.ToTensor()(original).unsqueeze(0)
    generated_tensor = transforms.ToTensor()(generated_image).unsqueeze(0)
    soft_mask = feather_mask(mask_full, kernel_size=15, sigma=2.4)
    composited = composite_hair(original_tensor, generated_tensor, soft_mask)
    result = to_pil_image(composited.squeeze(0).clamp(0, 1))

    output_dir = BASE_DIR / "outputs" / "hair_only"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = Path(args.output) if args.output else output_dir / f"{image_path.stem}_{target_name}.png"

    comparison = Image.new("RGB", (original.width * 3, original.height))
    comparison.paste(original, (0, 0))
    comparison.paste(mask_image.convert("RGB"), (original.width, 0))
    comparison.paste(result, (original.width * 2, 0))
    comparison.save(output_path)

    mask_path = output_path.with_name(output_path.stem + "_mask.png")
    result_path = output_path.with_name(output_path.stem + "_result.png")
    mask_image.save(mask_path)
    result.save(result_path)

    hair_change = (generated - original_small).abs() * mask_small
    outside_change = (generated - original_small).abs() * (1.0 - mask_small)
    print("목표 스타일:", target_name)
    print("체크포인트:", checkpoint_path)
    print("비교 이미지:", output_path)
    print("결과만:", result_path)
    print("머리카락 평균 변화:", float(hair_change.mean()))
    print("얼굴/배경 평균 변화:", float(outside_change.mean()))


if __name__ == "__main__":
    main()
