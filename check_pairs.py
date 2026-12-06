
import json
from collections import defaultdict, Counter

path = "dataset/hairstyle/processed/metadata.jsonl"

stats = defaultdict(Counter)

with open(path, "r", encoding="utf-8") as f:
    for line in f:
        item = json.loads(line)

        status = item.get("before_after", "unknown")
        style = item.get("basestyle", "unknown")

        stats[status][style] += 1

print("========== 상태별 헤어스타일 분포 ==========")

for status, counts in stats.items():
    print(f"\n[{status}]")
    for style, count in counts.most_common():
        print(f"{style}: {count}")
