from pathlib import Path

import great_expectations as gx
import pandas as pd
from PIL import Image, UnidentifiedImageError


def resolve_path(p_str: str) -> Path:
    p = Path(str(p_str))
    if p.exists():
        return p
    return Path("data") / p


def check_images(df: pd.DataFrame, min_dim: int = 32) -> None:
    path_col = "resolved_path" if "resolved_path" in df.columns else "file"
    errors: list[str] = []

    for raw_p in df[path_col]:
        img_path = resolve_path(raw_p)
        if not img_path.exists():
            errors.append(f"Eksik dosya: {img_path}")
            continue
        try:
            with Image.open(img_path) as im:
                im.verify()
            with Image.open(img_path) as im:
                w, h = im.size
                if w < min_dim or h < min_dim:
                    errors.append(f"Kucuk gorsel ({w}x{h}): {img_path}")
        except (OSError, UnidentifiedImageError, ValueError) as exc:
            errors.append(f"Bozuk gorsel ({exc}): {img_path}")

    if errors:
        raise AssertionError("Gorsel kalite hatasi:\n" + "\n".join(errors[:10]))


def validate_with_gx(df: pd.DataFrame, split_name: str, min_rows: int) -> None:
    context = gx.get_context()
    datasource = context.sources.add_pandas(name=f"ds_{split_name}")
    asset = datasource.add_dataframe_asset(name=f"asset_{split_name}")
    batch_request = asset.build_batch_request(dataframe=df)
    validator = context.get_validator(batch_request=batch_request)

    checks = [
        validator.expect_table_row_count_to_be_between(min_value=min_rows),
        validator.expect_column_values_to_not_be_null(column="file"),
        validator.expect_column_values_to_not_be_null(column="label"),
        validator.expect_column_values_to_be_in_set(column="label", value_set=["real", "ai"]),
    ]

    if "generator" in df.columns:
        checks.append(validator.expect_column_values_to_not_be_null(column="generator"))

    failed = []
    for res in checks:
        if not res.success:
            failed.append(f"{res.expectation_config.expectation_type} -> {res.result}")

    if failed:
        raise AssertionError(f"[{split_name}] Great Expectations basarisiz:\n" + "\n".join(failed))


def main() -> None:
    splits_dir = Path("data/splits")
    targets = [
        ("train", splits_dir / "train.csv", 50),
        ("val", splits_dir / "val.csv", 10),
        ("test", splits_dir / "test.csv", 10),
        ("final_test", splits_dir / "final_test.csv", 50),
    ]

    for split_name, csv_path, min_rows in targets:
        if not csv_path.exists():
            raise FileNotFoundError(f"Split dosyasi bulunamadi: {csv_path}")
        df = pd.read_csv(csv_path)
        validate_with_gx(df, split_name=split_name, min_rows=min_rows)
        check_images(df, min_dim=32)
        print(f"[GX OK] {split_name}: {len(df)} satir ve gorseller dogrulandi.")


if __name__ == "__main__":
    main()
