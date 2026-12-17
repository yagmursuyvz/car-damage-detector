from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import great_expectations as gx
import pandas as pd
from PIL import Image, UnidentifiedImageError

DATA_DIR = Path("data/damage_labels")
SPLITS = ["train", "val", "test"]
EXPECTED_CLASSES = ["broken-glass", "part-damage", "scratch", "wheel-damage"]
VALID_EXTS = [".jpg", ".jpeg", ".png", ".webp"]


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_metadata() -> tuple[pd.DataFrame, list[dict]]:
    rows = []
    hash_to_splits: dict[str, set[str]] = defaultdict(set)
    hash_to_files: dict[str, list[str]] = defaultdict(list)

    for split in SPLITS:
        split_dir = DATA_DIR / split
        if not split_dir.exists():
            raise FileNotFoundError(f"Eksik split klasörü: {split_dir}")

        for cls_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            for fp in sorted(p for p in cls_dir.iterdir() if p.is_file()):
                is_valid = True
                width, height = 0, 0
                try:
                    with Image.open(fp) as img:
                        img.verify()
                    with Image.open(fp) as img:
                        width, height = img.size
                except (OSError, UnidentifiedImageError):
                    is_valid = False

                md5 = file_md5(fp) if is_valid else ""
                if md5:
                    hash_to_splits[md5].add(split)
                    hash_to_files[md5].append(str(fp))

                rows.append(
                    {
                        "split": split,
                        "label": cls_dir.name,
                        "path": str(fp),
                        "ext": fp.suffix.lower(),
                        "is_valid_image": is_valid,
                        "width": width,
                        "height": height,
                        "md5": md5,
                    }
                )

    leaks = [
        {"md5": h, "files": hash_to_files[h]}
        for h, splits in hash_to_splits.items()
        if len(splits) > 1
    ]
    df = pd.DataFrame(rows)
    df["has_cross_split_leak"] = df["md5"].apply(lambda h: bool(h) and len(hash_to_splits[h]) > 1)
    return df, leaks


def run_ge_checks(df: pd.DataFrame) -> dict:
    # Great Expectations 0.x ve 1.x sürümleriyle uyumlu çalışma
    ge_df = None
    try:
        ge_df = gx.from_pandas(df)
    except AttributeError:
        context = gx.get_context()
        ds = context.data_sources.add_pandas("damage_ds")
        asset = ds.add_dataframe_asset(name="damage_asset")
        batch_def = asset.add_batch_definition_whole_dataframe("damage_batch")
        batch = batch_def.get_batch(batch_parameters={"dataframe": df})
        suite = context.suites.add(gx.ExpectationSuite(name="damage_data_suite"))
        suite.add_expectation(gx.expectations.ExpectColumnValuesToBeInSet(column="split", value_set=SPLITS))
        suite.add_expectation(gx.expectations.ExpectColumnValuesToBeInSet(column="label", value_set=EXPECTED_CLASSES))
        suite.add_expectation(gx.expectations.ExpectColumnValuesToBeInSet(column="ext", value_set=VALID_EXTS))
        suite.add_expectation(gx.expectations.ExpectColumnValuesToBeInSet(column="is_valid_image", value_set=[True]))
        suite.add_expectation(gx.expectations.ExpectColumnValuesToBeInSet(column="has_cross_split_leak", value_set=[False]))
        suite.add_expectation(gx.expectations.ExpectColumnValuesToNotBeNull(column="md5"))
        res = batch.validate(suite)
        return res.to_json_dict()

    results = [
        ge_df.expect_column_values_to_be_in_set("split", SPLITS),
        ge_df.expect_column_values_to_be_in_set("label", EXPECTED_CLASSES),
        ge_df.expect_column_values_to_be_in_set("ext", VALID_EXTS),
        ge_df.expect_column_values_to_be_in_set("is_valid_image", [True]),
        ge_df.expect_column_values_to_be_in_set("has_cross_split_leak", [False]),
        ge_df.expect_column_values_to_not_be_null("md5"),
    ]
    success = all(r["success"] for r in results)
    return {
        "success": success,
        "results": [
            {
                "expectation": r["expectation_config"]["expectation_type"],
                "column": r["expectation_config"]["kwargs"].get("column"),
                "success": r["success"],
            }
            for r in results
        ],
    }


def main() -> None:
    df, leaks = collect_metadata()
    print("=== VERİ SETİ ÖZETİ ===")
    print(df.groupby(["split", "label"]).size().unstack(fill_value=0))
    print(f"\nToplam görsel: {len(df)}")
    print(f"Bozuk görsel: {(~df['is_valid_image']).sum()}")
    print(f"Splitler arası VERİ SIZINTISI (MD5): {len(leaks)}")

    if leaks:
        print("\n[KRİTİK] Splitler arası aynı dosyalar bulundu:")
        for leak in leaks[:10]:
            print(f"  - {leak['files']}")

    ge_result = run_ge_checks(df)
    out_path = Path("artifacts/damage_data_ge_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(ge_result, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nGreat Expectations raporu kaydedildi: {out_path}")
    print("GE SONUCU:", "BAŞARILI ✅" if ge_result.get("success") else "BAŞARISIZ ❌")


if __name__ == "__main__":
    main()

