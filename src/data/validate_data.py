from pathlib import Path

import pandas as pd
from PIL import Image, UnidentifiedImageError


def validate_split_csv(csv_path: Path, min_size: int = 32) -> None:
    df = pd.read_csv(csv_path)
    if df.empty:
        raise AssertionError(f"{csv_path} bos!")

    corrupt_files = []
    small_files = []

    for p_str in df["resolved_path"]:
        img_path = Path(p_str)
        if not img_path.exists():
            corrupt_files.append(f"{p_str} (bulunamadi)")
            continue
        try:
            with Image.open(img_path) as im:
                im.verify()
            with Image.open(img_path) as im:
                w, h = im.size
                if w < min_size or h < min_size:
                    small_files.append(f"{p_str} ({w}x{h})")
        except (OSError, UnidentifiedImageError, ValueError) as exc:
            corrupt_files.append(f"{p_str} ({exc})")

    if corrupt_files:
        raise AssertionError(f"[{csv_path.name}] Bozuk/eksik dosyalar: {corrupt_files[:10]}")
    if small_files:
        raise AssertionError(f"[{csv_path.name}] Cok kucuk gorseller: {small_files[:10]}")

    print(f"[OK] {csv_path.name}: {len(df)} satir dogrulandi. Sinif dagilimi:")
    print(df["label"].value_counts().to_dict())


def main() -> None:
    splits_dir = Path("data/splits")
    for name in ["train.csv", "val.csv", "test.csv", "final_test.csv"]:
        validate_split_csv(splits_dir / name)


if __name__ == "__main__":
    main()
