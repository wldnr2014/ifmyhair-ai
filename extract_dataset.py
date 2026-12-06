
import os
import io
import pyarrow.parquet as pq
from PIL import Image

# 프로젝트 데이터 경로
BASE_DIR = "dataset"
RAW_DIR = os.path.join(BASE_DIR, "raw")


def extract_dataset(parquet_name, split):
    file_path = os.path.join(RAW_DIR, parquet_name)

    image_dir = os.path.join(BASE_DIR, "images", split)
    mask_dir = os.path.join(BASE_DIR, "masks", split)

    os.makedirs(image_dir, exist_ok=True)
    os.makedirs(mask_dir, exist_ok=True)

    parquet_file = pq.ParquetFile(file_path)

    count = 0

    print(f"\n[{split}] 데이터 추출 시작")

    # 데이터를 조금씩 읽어 메모리 사용량을 줄임
    for batch in parquet_file.iter_batches(batch_size=32):
        for row in batch.to_pylist():
            try:
                image_data = row["image"]["bytes"]
                mask_data = row["mask"]["bytes"]

                image = Image.open(
                    io.BytesIO(image_data)
                ).convert("RGB")

                mask = Image.open(
                    io.BytesIO(mask_data)
                ).convert("L")

                filename = f"{count:05d}.png"

                image.save(
                    os.path.join(image_dir, filename)
                )

                mask.save(
                    os.path.join(mask_dir, filename)
                )

                count += 1

            except Exception as e:
                print(f"데이터 추출 오류: {e}")

    print(f"[{split}] 추출 완료: {count}장")


if __name__ == "__main__":
    extract_dataset(
        "train-00000-of-00001.parquet",
        "train"
    )

    extract_dataset(
        "test-00000-of-00001.parquet",
        "test"
    )

    print("\n모든 데이터 추출 작업 완료!")
