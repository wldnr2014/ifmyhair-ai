
import os
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from models.hair_segmentation import HairSegmentationUNet


# ==========================================
# 1. 기본 설정
# ==========================================

IMAGE_SIZE = 256
BATCH_SIZE = 4
EPOCHS = 20
LEARNING_RATE = 0.001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.manual_seed(42)
np.random.seed(42)

print("사용 장치:", DEVICE)


# ==========================================
# 2. 데이터셋 클래스
# ==========================================

class HairDataset(Dataset):

    def __init__(self, image_dir, mask_dir):
        self.image_dir = image_dir
        self.mask_dir = mask_dir

        self.image_files = sorted([
            f for f in os.listdir(image_dir)
            if f.endswith(".png")
        ])

        self.mask_files = sorted([
            f for f in os.listdir(mask_dir)
            if f.endswith(".png")
        ])

        if self.image_files != self.mask_files:
            raise ValueError("이미지와 마스크 파일이 일치하지 않습니다.")

        if len(self.image_files) == 0:
            raise ValueError("데이터가 없습니다.")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, index):

        filename = self.image_files[index]

        image_path = os.path.join(
            self.image_dir, filename
        )

        mask_path = os.path.join(
            self.mask_dir, filename
        )

        # 원본 이미지 불러오기
        image = Image.open(image_path).convert("RGB")

        # 헤어 마스크 불러오기
        mask = Image.open(mask_path).convert("L")

        # 이미지 크기 통일
        image = image.resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.BILINEAR
        )

        # 마스크는 최근접 보간으로 크기 변경
        mask = mask.resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.NEAREST
        )

        # 이미지: 0~1 범위로 변환
        image = np.array(image, dtype=np.float32) / 255.0
        image = torch.from_numpy(image).permute(2, 0, 1)

        # 마스크: 검정 0, 흰색 1
        mask = np.array(mask, dtype=np.float32)
        mask = (mask >= 128).astype(np.float32)

        mask = torch.from_numpy(mask).unsqueeze(0)

        return image, mask


# ==========================================
# 3. Train / Test 데이터 준비
# ==========================================

train_dataset = HairDataset(
    "dataset/images/train",
    "dataset/masks/train"
)

test_dataset = HairDataset(
    "dataset/images/test",
    "dataset/masks/test"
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
print("Train 데이터:", len(train_dataset))
print("Test 데이터:", len(test_dataset))


# ==========================================
# 4. 모델 생성
# ==========================================

model = HairSegmentationUNet().to(DEVICE)

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

print("\n모델 생성 완료")
print("학습 파라미터:", sum(
    p.numel() for p in model.parameters()
))


# ==========================================
# 5. Train 학습
# ==========================================

print("\n===== 학습 시작 =====")

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0.0

    for images, masks in train_loader:

        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        # 기울기 초기화
        optimizer.zero_grad()

        # 예측
        outputs = model(images)

        # 손실 계산
        loss = criterion(outputs, masks)

        # 역전파
        loss.backward()

        # 가중치 업데이트
        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(train_loader)

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {average_loss:.4f}"
    )


# ==========================================
# 6. Test 성능 평가
# ==========================================

print("\n===== Test 평가 시작 =====")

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

        predictions = (probabilities >= 0.5).float()

        # 픽셀 정확도
        total_correct += (
            predictions == masks
        ).sum().item()

        total_pixels += masks.numel()

        # IoU와 Dice 계산용 값
        total_intersection += (
            predictions * masks
        ).sum().item()

        total_union += (
            predictions + masks - predictions * masks
        ).sum().item()

        total_prediction += predictions.sum().item()
        total_target += masks.sum().item()


pixel_accuracy = total_correct / total_pixels

iou = total_intersection / (total_union + 1e-7)

dice = (
    2 * total_intersection
    / (total_prediction + total_target + 1e-7)
)

print("\n===== 최종 평가 결과 =====")
print(f"Pixel Accuracy: {pixel_accuracy * 100:.2f}%")
print(f"IoU: {iou * 100:.2f}%")
print(f"Dice Score: {dice * 100:.2f}%")


# ==========================================
# 7. 모델 저장
# ==========================================

os.makedirs("models", exist_ok=True)

torch.save(
    model.state_dict(),
    "models/hair_segmentation.pth"
)

print("\n모델 저장 완료!")
print("저장 위치: models/hair_segmentation.pth")
