
import json
import random
from pathlib import Path
from collections import Counter, defaultdict

# 경로
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "dataset" / "hairstyle" / "processed"
OUTPUT_DIR = ROOT / "dataset" / "hairstyle" / "splits"

METADATA = DATA_DIR / "metadata.jsonl"
SEED = 42

random.seed(SEED)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 메타데이터 읽기
records = []

with open(METADATA, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            records.append(json.loads(line))

print("전체 데이터:", len(records))

# 이미지와 마스크 파일 확인
valid_records = []

for item in records:
    image_path = Path(item["image"])
    mask_path = Path(item["mask"])

    if image_path.exists() and mask_path.exists():
        valid_records.append(item)

print("파일 확인 성공:", len(valid_records))
print("파일 누락:", len(records) - len(valid_records))

# source별로 그룹화
source_groups = defaultdict(list)

for item in valid_records:
    source = item.get("source") or item["id"]
    source_groups[source].append(item)

# 각 source의 대표 스타일 확인
style_groups = defaultdict(list)

for source, items in source_groups.items():
    styles = Counter(
        item.get("basestyle", "unknown")
        for item in items
    )
    representative_style = styles.most_common(1)[0][0]
    style_groups[representative_style].append((source, items))

# 스타일별 source 그룹을 분리
train_data = []
val_data = []
test_data = []

for style, groups in style_groups.items():
    random.shuffle(groups)

    total = len(groups)
    train_count = int(total * 0.8)
    val_count = int(total * 0.1)

    train_groups = groups[:train_count]
    val_groups = groups[train_count:train_count + val_count]
    test_groups = groups[train_count + val_count:]

    for _, items in train_groups:
        train_data.extend(items)

    for _, items in val_groups:
        val_data.extend(items)

    for _, items in test_groups:
        test_data.extend(items)

# 결과 저장
splits = {
    "train": train_data,
    "validation": val_data,
    "test": test_data
}

for split_name, items in splits.items():
    output_path = OUTPUT_DIR / f"{split_name}.jsonl"

    with open(output_path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

# source 중복 검사
source_sets = {
    name: {
        item.get("source") or item["id"]
        for item in items
    }
    for name, items in splits.items()
}

assert source_sets["train"].isdisjoint(source_sets["validation"])
assert source_sets["train"].isdisjoint(source_sets["test"])
assert source_sets["validation"].isdisjoint(source_sets["test"])

# 결과 출력
print("\n========== 데이터 분리 완료 ==========")

for name, items in splits.items():
    print(f"\n[{name.upper()}]")
    print("이미지 수:", len(items))
    print("스타일:", dict(Counter(
        item.get("basestyle", "unknown")
        for item in items
    )))

print("\n전체 source 그룹:", len(source_groups))
print("Train source:", len(source_sets["train"]))
print("Validation source:", len(source_sets["validation"]))
print("Test source:", len(source_sets["test"]))

print("\n변환 전후 구분:", dict(Counter(
    item.get("before_after", "unknown")
    for item in valid_records
)))

print("\n저장 위치:", OUTPUT_DIR)
