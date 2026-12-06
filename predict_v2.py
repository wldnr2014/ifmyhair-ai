
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from models.hair_segmentation import HairSegmentationUNet
import os

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_SIZE = 384

# 모델 불러오기
model = HairSegmentationUNet().to(DEVICE)
model.load_state_dict(
    torch.load(
        "models/hair_segmentation_v2.pth",
        map_location=DEVICE
    )
)
model.eval()

# 테스트 이미지 불러오기
image_path = "dataset/images/test/00000.png"
mask_path = "dataset/masks/test/00000.png"

image = Image.open(image_path).convert("RGB")
original_size = image.size

resized_image = image.resize(
    (IMAGE_SIZE, IMAGE_SIZE),
    Image.Resampling.BILINEAR
)

image_tensor = transforms.ToTensor()(resized_image)
image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

# 예측
with torch.no_grad():
    output = model(image_tensor)
    prediction = torch.sigmoid(output)
    prediction = (prediction >= 0.5).float()

prediction = prediction.squeeze().cpu().numpy()
prediction = (prediction * 255).astype(np.uint8)

# 원본 크기로 복원
prediction_image = Image.fromarray(prediction)
prediction_image = prediction_image.resize(
    original_size,
    Image.Resampling.NEAREST
)

# 비교 이미지 제작
original = Image.open(image_path).convert("RGB")
actual_mask = Image.open(mask_path).convert("L")
predicted_mask = prediction_image.convert("L")

comparison = Image.new(
    "RGB",
    (original.width * 3, original.height)
)

comparison.paste(original, (0, 0))
comparison.paste(actual_mask.convert("RGB"), (original.width, 0))
comparison.paste(predicted_mask.convert("RGB"), (original.width * 2, 0))

os.makedirs("outputs", exist_ok=True)
comparison.save("outputs/prediction_v2_00000.png")

print("2차 모델 예측 완료!")
print("저장 위치: outputs/prediction_v2_00000.png")
