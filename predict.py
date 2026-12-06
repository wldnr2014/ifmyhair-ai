
import os
import numpy as np
from PIL import Image, ImageDraw

import torch

from models.hair_segmentation import HairSegmentationUNet


# ==========================================
# 1. 기본 설정
# ==========================================

IMAGE_SIZE = 256

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_PATH = "models/hair_segmentation.pth"

IMAGE_PATH = "dataset/images/test/00000.png"
MASK_PATH = "dataset/masks/test/00000.png"

OUTPUT_PATH = "outputs/prediction_00000.png"


# ==========================================
# 2. 학습된 모델 불러오기
# ==========================================

model = HairSegmentationUNet().to(DEVICE)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location=DEVICE)
)

model.eval()

print("학습된 AI 모델 불러오기 성공!")


# ==========================================
# 3. 테스트 이미지 불러오기
# ==========================================

image = Image.open(IMAGE_PATH).convert("RGB")
mask = Image.open(MASK_PATH).convert("L")

original_image = image.copy()

image = image.resize(
    (IMAGE_SIZE, IMAGE_SIZE),
    Image.Resampling.BILINEAR
)

mask = mask.resize(
    (IMAGE_SIZE, IMAGE_SIZE),
    Image.Resampling.NEAREST
)


# ==========================================
# 4. 이미지 전처리
# ==========================================

image_array = np.array(
    image, dtype=np.float32
) / 255.0

image_tensor = torch.from_numpy(
    image_array
).permute(2, 0, 1).unsqueeze(0)

image_tensor = image_tensor.to(DEVICE)


# ==========================================
# 5. AI 예측
# ==========================================

with torch.inference_mode():

    output = model(image_tensor)

    probability = torch.sigmoid(output)

    prediction = (probability >= 0.5).float()

prediction = prediction.squeeze().cpu().numpy()

prediction_mask = Image.fromarray(
    (prediction * 255).astype(np.uint8)
)


# ==========================================
# 6. 결과 이미지 제작
# ==========================================

original_image = original_image.resize(
    (IMAGE_SIZE, IMAGE_SIZE),
    Image.Resampling.BILINEAR
)

mask_rgb = mask.convert("RGB")
prediction_rgb = prediction_mask.convert("RGB")

canvas = Image.new(
    "RGB",
    (IMAGE_SIZE * 3, IMAGE_SIZE + 30),
    "white"
)

draw = ImageDraw.Draw(canvas)

# 제목
draw.text((10, 5), "Original", fill="black")
draw.text((IMAGE_SIZE + 10, 5), "Ground Truth", fill="black")
draw.text((IMAGE_SIZE * 2 + 10, 5), "AI Prediction", fill="black")

# 이미지 배치
canvas.paste(original_image, (0, 30))
canvas.paste(mask_rgb, (IMAGE_SIZE, 30))
canvas.paste(prediction_rgb, (IMAGE_SIZE * 2, 30))


# ==========================================
# 7. 결과 저장
# ==========================================

os.makedirs("outputs", exist_ok=True)

canvas.save(OUTPUT_PATH)

print("\n예측 완료!")
print("결과 저장 위치:", OUTPUT_PATH)
print("사용 장치:", DEVICE)
