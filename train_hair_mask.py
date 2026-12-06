"""Train the hair segmenter from the hairstyle dataset's polygon masks."""
import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from models.hair_segmentation import HairSegmentationUNet


ROOT = Path(__file__).parent


class PolygonHairDataset(Dataset):
    def __init__(self, split, size=256):
        split_path = ROOT / "dataset" / "hairstyle" / "splits_v2" / f"{split}.jsonl"
        self.items = []
        with split_path.open(encoding="utf-8") as file:
            for line in file:
                item = json.loads(line)
                if Path(item["image"]).is_file() and Path(item["mask"]).is_file():
                    self.items.append(item)
        self.size = size
        self.image_transform = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
        ])
        self.mask_transform = transforms.Compose([
            transforms.Resize((size, size), interpolation=transforms.InterpolationMode.NEAREST),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        item = self.items[index]
        with Image.open(item["image"]) as im:
            image = self.image_transform(im.convert("RGB"))
        with Image.open(item["mask"]) as im:
            mask = self.mask_transform(im.convert("L"))
        return image, (mask >= 0.5).float()


def loss_fn(logits, target):
    bce = F.binary_cross_entropy_with_logits(logits, target)
    probability = torch.sigmoid(logits)
    intersection = (probability * target).sum(dim=(1, 2, 3))
    dice = 1 - ((2 * intersection + 1) /
                (probability.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + 1))
    return bce + dice.mean()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(42)
    random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = PolygonHairDataset("train", args.size)
    if not dataset:
        raise RuntimeError("No labeled hairstyle images were found.")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=0, pin_memory=device.type == "cuda", drop_last=True)
    batches = iter(loader)
    model = HairSegmentationUNet().to(device)
    checkpoint = ROOT / "models" / "hair_segmentation_v2.pth"
    if args.resume and checkpoint.is_file():
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        print("Resuming segmenter from:", checkpoint, flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    model.train()
    total_steps = args.epochs * args.steps
    for step in range(total_steps):
        try:
            images, masks = next(batches)
        except StopIteration:
            batches = iter(loader)
            images, masks = next(batches)
        images, masks = images.to(device), masks.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=device.type == "cuda"):
            logits = model(images)
            loss = loss_fn(logits, masks)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if (step + 1) % 50 == 0:
            print(f"Step [{step + 1}/{total_steps}] loss={loss.item():.4f}", flush=True)

    output = ROOT / "models" / "hair_segmentation_v2.pth"
    torch.save(model.cpu().state_dict(), output)
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
