
import os
import numpy as np
from PIL import Image, ImageEnhance

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from models.hair_segmentation import HairSegmentationUNet


# ==========================================
# 1. 기본 설정
# ==========================================

IMAGE_SIZE = 384
BATCH_SIZE = 2
EPOCHS = 30
LEARNING_RATE = 0.001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.manual_seed(42)
np.random.seed(42)

print("사용 장치:", DEVICE)


# ==========================================
# 2. 데이터셋
# ==========================================

class HairDataset(Dataset):

    def __init__(self, image_dir, mask_dir, augment=False):

        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.augment = augment

        self.image_files = sorted([
            f for f in os.listdir(image_dir)
            if f.endswith(".png")
        ])

        self.mask_files = sorted([
            f for f in os.listdir(mask_dir)
            if f.endswith(".png")
        ])

        if self.image_files != self.mask_files:
            raise ValueError("이미지와 마스크가 일치하지 않습니다.")

        if not self.image_files:
            raise ValueError("데이터가 없습니다.")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, index):

        filename = self.image_files[index]

        image = Image.open(
            os.path.join(self.image_dir, filename)
        ).convert("RGB")

        mask = Image.open(
            os.path.join(self.mask_dir, filename)
        ).convert("L")

        # 좌우 반전: 이미지와 마스크에 동일하게 적용
        if self.augment and np.random.rand() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

        # 회전: 이미지와 마스크의 위치를 동일하게 유지
        if self.augment and np.random.rand() < 0.5:

            angle = np.random.uniform(-10, 10)

            image = image.rotate(
                angle,
                resample=Image.Resampling.BILINEAR
            )

            mask = mask.rotate(
                angle,
                resample=Image.Resampling.NEAREST
            )

        # 밝기와 색상 변화는 원본 이미지에만 적용
        if self.augment:

            if np.random.rand() < 0.5:
                image = ImageEnhance.Brightness(image).enhance(
                    np.random.uniform(0.8, 1.2)
                )

            if np.random.rand() < 0.5:
                image = ImageEnhance.Color(image).enhance(
                    np.random.uniform(0.8, 1.2)
                )

        # 크기 통일
        image = image.resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.BILINEAR
        )

        mask = mask.resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.NEAREST
        )

        # 이미지 텐서 변환
        image = np.array(image, dtype=np.float32) / 255.0

        image = torch.from_numpy(
            image
        ).permute(2, 0, 1)

        # 마스크 텐서 변환
        mask = np.array(mask, dtype=np.float32)

        mask = (mask >= 128).astype(np.float32)

        mask = torch.from_numpy(mask).unsqueeze(0)

        return image, mask


# ==========================================
# 3. Train / Test 데이터 준비
# ==========================================

train_dataset = HairDataset(
    "dataset/images/train",
    "dataset/masks/train",
    augment=True
)

test_dataset = HairDataset(
    "dataset/images/test",
    "dataset/masks/test",
    augment=False
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

print("\n데이터 준비 완료")
print("Train:", len(train_dataset))
print("Test:", len(test_dataset))


# ==========================================
# 4. Dice Loss
# ==========================================

class DiceLoss(nn.Module):

    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, outputs, targets):

        probabilities = torch.sigmoid(outputs)

        probabilities = probabilities.reshape(
            probabilities.size(0), -1
        )

        targets = targets.reshape(
            targets.size(0), -1
        )

        intersection = (
            probabilities * targets
        ).sum(dim=1)

        dice = (
            2 * intersection + self.smooth
        ) / (
            probabilities.sum(dim=1)
            + targets.sum(dim=1)
            + self.smooth
        )

        return 1 - dice.mean()


# ==========================================
# 5. 결합 손실 함수
# ==========================================

bce_loss = nn.BCEWithLogitsLoss()
dice_loss = DiceLoss()

def combined_loss(outputs, targets):

    bce = bce_loss(outputs, targets)
    dice = dice_loss(outputs, targets)

    return 0.5 * bce + 0.5 * dice


# ==========================================
# 6. 모델 생성
# ==========================================

model = HairSegmentationUNet().to(DEVICE)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

print("\n2차 모델 생성 완료")


# ==========================================
# 7. Train 학습
# ==========================================

print("\n===== 2차 학습 시작 =====")

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0.0

    for images, masks in train_loader:

        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = combined_loss(outputs, masks)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(train_loader)

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {average_loss:.4f}"
    )


# ==========================================
# 8. Test 평가
# ==========================================

print("\n===== 2차 Test 평가 =====")

model.eval()

total_correct = 0
total_pixels = 0

total_intersection = 0
total_union = 0
total_prediction = 0
total_target = 0

with torch.no_grad():

    for images, masks in test_loader:

        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        outputs = model(images)

        probabilities = torch.sigmoid(outputs)

        predictions = (
            probabilities >= 0.5
        ).float()

        total_correct += (
            predictions == masks
        ).sum().item()

        total_pixels += masks.numel()

        total_intersection += (
            predictions * masks
        ).sum().item()

        total_union += (
            predictions + masks - predictions * masks
        ).sum().item()

        total_prediction += predictions.sum().item()
        total_target += masks.sum().item()


pixel_accuracy = total_correct / total_pixels

iou = total_intersection / (
    total_union + 1e-7
)

dice = (
    2 * total_intersection
    / (total_prediction + total_target + 1e-7)
)

print("\n===== 2차 최종 결과 =====")

print(f"Pixel Accuracy: {pixel_accuracy * 100:.2f}%")
print(f"IoU: {iou * 100:.2f}%")
print(f"Dice Score: {dice * 100:.2f}%")


# ==========================================
# 9. 모델 저장
# ==========================================

torch.save(
    model.state_dict(),
    "models/hair_segmentation_v2.pth"
)

print("\n2차 모델 저장 완료!")
print("저장 위치: models/hair_segmentation_v2.pth")
