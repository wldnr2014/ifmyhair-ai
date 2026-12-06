
import json
from pathlib import Path
from collections import Counter
from PIL import Image, ImageDraw

# 경로 설정
BASE = Path(r"C:\ifmyhair_ai\dataset\hairstyle")

IMAGE_ROOT = BASE / "images" / "extracted"
LABEL_ROOT = BASE / "labels" / "matched"

OUTPUT = BASE / "processed"
IMAGE_OUT = OUTPUT / "images"
MASK_OUT = OUTPUT / "masks"

SIZE = (256, 256)

IMAGE_OUT.mkdir(parents=True, exist_ok=True)
MASK_OUT.mkdir(parents=True, exist_ok=True)


# 이미지 파일 목록 생성
print("이미지 목록 검색 중...")

image_map = {}

for path in IMAGE_ROOT.rglob("*.jpg"):
    key = path.stem.replace("-", "_")
    image_map[key] = path

print("이미지 수:", len(image_map))


# polygon 데이터 파싱
def parse_polygon(value):
    if isinstance(value, str):
        value = json.loads(value)

    rings = []

    def collect(item):
        if not isinstance(item, list):
            return

        if item and all(
            isinstance(point, dict)
            and "x" in point
            and "y" in point
            for point in item
        ):
            rings.append(item)
        else:
            for child in item:
                collect(child)

    collect(value)
    return rings


# polygon을 마스크에 그리기
def draw_polygons(draw, rings, width, height, base_width, base_height, fill):
    for ring in rings:
        points = [
            (
                point["x"] * width / base_width,
                point["y"] * height / base_height
            )
            for point in ring
        ]

        if len(points) >= 3:
            draw.polygon(points, fill=fill)


# 데이터 처리
total = 0
success = 0
missing_images = 0
invalid_labels = 0
style_counts = Counter()

metadata_path = OUTPUT / "metadata.jsonl"

print("전처리 시작...")

with open(metadata_path, "w", encoding="utf-8") as metadata:

    for label_path in LABEL_ROOT.glob("*.json"):
        total += 1

        try:
            with open(label_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            key = label_path.stem

            # 이미지 연결
            image_path = image_map.get(key)

            if image_path is None:
                missing_images += 1
                continue

            # 이미지 읽기
            image = Image.open(image_path).convert("RGB")
            original_width, original_height = image.size

            # polygon 파싱
            polygon1 = parse_polygon(data.get("polygon1", "[]"))
            polygon2 = parse_polygon(data.get("polygon2", "[]"))

            if not polygon1:
                invalid_labels += 1
                continue

            # 머리카락 마스크 생성
            mask = Image.new(
                "L",
                (original_width, original_height),
                0
            )

            draw = ImageDraw.Draw(mask)

            base_width = int(data.get("width") or original_width)
            base_height = int(data.get("height") or original_height)

            # 바깥쪽 머리카락 영역
            draw_polygons(
                draw, polygon1,
                original_width, original_height,
                base_width, base_height,
                255
            )

            # 안쪽 제외 영역
            draw_polygons(
                draw, polygon2,
                original_width, original_height,
                base_width, base_height,
                0
            )

            # 256x256 변환
            image = image.resize(SIZE, Image.Resampling.LANCZOS)
            mask = mask.resize(SIZE, Image.Resampling.NEAREST)

            # 저장
            image_file = IMAGE_OUT / f"{key}.jpg"
            mask_file = MASK_OUT / f"{key}.png"

            image.save(image_file, quality=92)
            mask.save(mask_file)

            # 스타일 정보 저장
            record = {
                "id": key,
                "image": str(image_file),
                "mask": str(mask_file),
                "source": data.get("source"),
                "basestyle": data.get("basestyle"),
                "length": data.get("length"),
                "curl": data.get("curl"),
                "bang": data.get("bang"),
                "color": data.get("color"),
                "side": data.get("side"),
                "sex": data.get("sex"),
                "before_after": data.get("before-after")
            }

            metadata.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

            style_counts[str(data.get("basestyle"))] += 1
            success += 1

        except Exception as e:
            invalid_labels += 1
            print("오류:", label_path.name, str(e))

        if total % 500 == 0:
            print(
                f"진행: {total:,} / "
                f"{len(list(LABEL_ROOT.glob('*.json'))):,}"
            )


# 결과
print("\n========== 전처리 완료 ==========")
print("전체 라벨:", total)
print("처리 성공:", success)
print("이미지 누락:", missing_images)
print("라벨 오류:", invalid_labels)

print("\n헤어스타일 분포:")

for name, count in style_counts.most_common(20):
    print(f"{name}: {count}")

print("\n저장 위치:", OUTPUT)
