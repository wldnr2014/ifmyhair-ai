import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from dataset.hairstyle_dataset import HairstyleDataset
from models.hair_blend import background_preservation_loss, hair_region_l1
from models.hairstyle_discriminator import HairstyleDiscriminator
from models.hairstyle_generator_v2 import HairstyleGeneratorV2 as HairstyleGenerator


BASE_DIR = Path(__file__).parent
SPLIT_DIR = BASE_DIR / "dataset" / "hairstyle" / "splits_v2"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
PREVIEW_DIR = BASE_DIR / "outputs" / "gan_preview_hair_only"
DEFAULT_CHECKPOINT = CHECKPOINT_DIR / "hairstyle_gan_hair_only.pth"
RESUME_CANDIDATES = [
    DEFAULT_CHECKPOINT,
    CHECKPOINT_DIR / "hairstyle_gan_v2_500step.pth",
    CHECKPOINT_DIR / "hairstyle_gan_v2_pilot.pth",
]


def discriminator_loss(real_output, fake_output):
    real_loss = F.relu(1.0 - real_output).mean()
    fake_loss = F.relu(1.0 + fake_output).mean()
    return real_loss + fake_loss


def adversarial_loss(fake_output):
    return -fake_output.mean()


def set_requires_grad(models, requires_grad):
    for model in models:
        for parameter in model.parameters():
            parameter.requires_grad_(requires_grad)


def repeat_loader(loader):
    """Repeat shuffled epochs without itertools.cycle caching every batch."""
    while True:
        yield from loader


def parse_args():
    parser = argparse.ArgumentParser(description="머리카락만 바꾸는 헤어스타일 GAN 학습")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--lambda-cycle", type=float, default=8.0)
    parser.add_argument("--lambda-identity", type=float, default=0.5)
    parser.add_argument("--lambda-background", type=float, default=8.0)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


def find_resume_path(explicit):
    if explicit:
        path = Path(explicit)
        if not path.exists():
            raise FileNotFoundError(path)
        return path
    for path in RESUME_CANDIDATES:
        if path.exists():
            return path
    return None


def main():
    args = parse_args()

    CHECKPOINT_DIR.mkdir(exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    build_dataset = HairstyleDataset(
        SPLIT_DIR / "train.jsonl",
        image_size=args.image_size,
        style_filter="빌드",
    )
    hippie_dataset = HairstyleDataset(
        SPLIT_DIR / "train.jsonl",
        image_size=args.image_size,
        style_filter="히피",
    )

    if len(build_dataset) == 0 or len(hippie_dataset) == 0:
        raise RuntimeError("빌드 또는 히피 학습 데이터가 비어 있습니다.")

    build_loader = DataLoader(
        build_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=True,
        pin_memory=use_amp,
    )
    hippie_loader = DataLoader(
        hippie_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=True,
        pin_memory=use_amp,
    )

    generator = HairstyleGenerator(num_styles=2).to(device)
    discriminator_build = HairstyleDiscriminator().to(device)
    discriminator_hippie = HairstyleDiscriminator().to(device)

    optimizer_G = torch.optim.Adam(
        generator.parameters(),
        lr=args.lr,
        betas=(0.5, 0.999),
    )
    optimizer_D = torch.optim.Adam(
        list(discriminator_build.parameters()) + list(discriminator_hippie.parameters()),
        lr=args.lr,
        betas=(0.5, 0.999),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 0
    resume_path = None if args.no_resume else find_resume_path(args.resume)
    if resume_path is not None:
        checkpoint = torch.load(resume_path, map_location=device)
        generator.load_state_dict(checkpoint["generator"])
        discriminator_build.load_state_dict(checkpoint["discriminator_build"])
        discriminator_hippie.load_state_dict(checkpoint["discriminator_hippie"])
        optimizer_G.load_state_dict(checkpoint["optimizer_G"])
        optimizer_D.load_state_dict(checkpoint["optimizer_D"])
        if "scaler" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = int(checkpoint.get("epoch", 0))
        print("이어서 학습:", resume_path)
        print("시작 에폭:", start_epoch)

    def autocast_context():
        return torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=use_amp,
        )

    build_iterator = repeat_loader(build_loader)
    hippie_iterator = repeat_loader(hippie_loader)
    build_style = torch.zeros(args.batch_size, dtype=torch.long, device=device)
    hippie_style = torch.ones(args.batch_size, dtype=torch.long, device=device)
    models_D = [discriminator_build, discriminator_hippie]

    print("===================================")
    print("헤어스타일 GAN 학습 (머리카락만 변경)")
    print("장치:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    print("빌드 이미지:", len(build_dataset))
    print("히피 이미지:", len(hippie_dataset))
    print("Batch Size:", args.batch_size)
    print("AMP:", use_amp)
    print("===================================")

    for epoch in range(start_epoch, start_epoch + args.epochs):
        generator.train()
        discriminator_build.train()
        discriminator_hippie.train()

        total_G = 0.0
        total_D = 0.0

        for step in range(args.steps):
            build_batch = next(build_iterator)
            hippie_batch = next(hippie_iterator)

            real_build = build_batch["image"].to(device, non_blocking=True)
            mask_build = build_batch["mask"].to(device, non_blocking=True)
            real_hippie = hippie_batch["image"].to(device, non_blocking=True)
            mask_hippie = hippie_batch["mask"].to(device, non_blocking=True)

            optimizer_D.zero_grad(set_to_none=True)

            with torch.no_grad():
                with autocast_context():
                    fake_hippie = generator(real_build, mask_build, hippie_style)
                    fake_build = generator(real_hippie, mask_hippie, build_style)

            with autocast_context():
                loss_D_build = discriminator_loss(
                    discriminator_build(real_build, mask_build),
                    discriminator_build(fake_build.detach(), mask_hippie),
                )
                loss_D_hippie = discriminator_loss(
                    discriminator_hippie(real_hippie, mask_hippie),
                    discriminator_hippie(fake_hippie.detach(), mask_build),
                )
                loss_D = (loss_D_build + loss_D_hippie) * 0.5

            scaler.scale(loss_D).backward()
            scaler.step(optimizer_D)

            set_requires_grad(models_D, False)
            optimizer_G.zero_grad(set_to_none=True)

            with autocast_context():
                fake_hippie = generator(real_build, mask_build, hippie_style)
                fake_build = generator(real_hippie, mask_hippie, build_style)

                reconstructed_build = generator(fake_hippie, mask_build, build_style)
                reconstructed_hippie = generator(fake_build, mask_hippie, hippie_style)

                identity_build = generator(real_build, mask_build, build_style)
                identity_hippie = generator(real_hippie, mask_hippie, hippie_style)

                loss_adv = (
                    adversarial_loss(discriminator_hippie(fake_hippie, mask_build))
                    + adversarial_loss(discriminator_build(fake_build, mask_hippie))
                ) * 0.5

                loss_cycle = hair_region_l1(
                    reconstructed_build, real_build, mask_build
                ) + hair_region_l1(reconstructed_hippie, real_hippie, mask_hippie)

                loss_identity = hair_region_l1(
                    identity_build, real_build, mask_build
                ) + hair_region_l1(identity_hippie, real_hippie, mask_hippie)

                loss_background = background_preservation_loss(
                    fake_hippie, real_build, mask_build
                ) + background_preservation_loss(
                    fake_build, real_hippie, mask_hippie
                )

                loss_G = (
                    loss_adv
                    + args.lambda_cycle * loss_cycle
                    + args.lambda_identity * loss_identity
                    + args.lambda_background * loss_background
                )

            scaler.scale(loss_G).backward()
            scaler.step(optimizer_G)
            scaler.update()
            set_requires_grad(models_D, True)

            total_G += loss_G.detach().item()
            total_D += loss_D.detach().item()

            if (step + 1) % 10 == 0:
                hair_change = (
                    (fake_hippie - real_build).abs() * mask_build
                ).mean().item()
                print(
                    f"Epoch [{epoch + 1}/{start_epoch + args.epochs}] "
                    f"Step [{step + 1}/{args.steps}] "
                    f"G: {loss_G.item():.4f} "
                    f"D: {loss_D.item():.4f} "
                    f"bg: {loss_background.item():.5f} "
                    f"hair: {hair_change:.4f}"
                )

        avg_G = total_G / args.steps
        avg_D = total_D / args.steps
        print("\n에폭 완료", epoch + 1)
        print("Generator Loss:", round(avg_G, 4))
        print("Discriminator Loss:", round(avg_D, 4))

        generator.eval()
        with torch.no_grad():
            with autocast_context():
                preview_build = generator(real_build, mask_build, hippie_style)
                preview_hippie = generator(real_hippie, mask_hippie, build_style)

        preview = torch.cat(
            [real_build, preview_build, real_hippie, preview_hippie],
            dim=0,
        )
        save_image(
            ((preview.float() + 1.0) / 2.0).clamp(0.0, 1.0),
            PREVIEW_DIR / f"epoch_{epoch + 1}.png",
            nrow=2,
        )

        checkpoint = {
            "epoch": epoch + 1,
            "generator": generator.state_dict(),
            "discriminator_build": discriminator_build.state_dict(),
            "discriminator_hippie": discriminator_hippie.state_dict(),
            "optimizer_G": optimizer_G.state_dict(),
            "optimizer_D": optimizer_D.state_dict(),
            "scaler": scaler.state_dict(),
            "loss_G": avg_G,
            "loss_D": avg_D,
        }
        torch.save(checkpoint, DEFAULT_CHECKPOINT)
        torch.save(checkpoint, CHECKPOINT_DIR / f"hairstyle_gan_hair_only_epoch_{epoch + 1}.pth")
        print("모델 저장:", DEFAULT_CHECKPOINT)

    print("\n학습 종료")


if __name__ == "__main__":
    main()
