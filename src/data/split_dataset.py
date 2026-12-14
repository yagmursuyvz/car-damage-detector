import hashlib
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def resolve_image_path(rel_or_full: str, data_root: Path = Path("data")) -> Path:
    p = Path(str(rel_or_full))
    if p.exists():
        return p
    return data_root / p


def file_md5(path: Path) -> str:
    if not path.exists():
        return ""
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def main(
    metadata_path: str = "data/metadata.csv",
    out_dir: str = "data/splits",
    random_state: int = 42,
) -> None:
    df = pd.read_csv(metadata_path)

    required_cols = {"file", "set", "label"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"metadata.csv eksik kolonlar iceriyor: {missing}")

    if "generator" not in df.columns:
        df["generator"] = "real"

    df["resolved_path"] = df["file"].apply(lambda x: str(resolve_image_path(x)))
    df["md5"] = df["resolved_path"].apply(lambda x: file_md5(Path(x)))

    dev_df = df[df["set"] == "development"].copy()
    final_test_df = df[df["set"] == "final_test"].copy()

    if dev_df.empty:
        raise ValueError("set == 'development' olan satir bulunamadi.")

    dev_hashes = set(dev_df["md5"]) - {""}
    final_hashes = set(final_test_df["md5"]) - {""}
    overlap = dev_hashes.intersection(final_hashes)
    if overlap:
        raise ValueError(f"Veri sizintisi tespit edildi! Ortak md5 sayisi: {len(overlap)}")

    strat_dev = dev_df["label"].astype(str) + "_" + dev_df["generator"].astype(str)

    train_df, temp_df = train_test_split(
        dev_df,
        test_size=0.40,
        random_state=random_state,
        stratify=strat_dev,
    )

    strat_temp = temp_df["label"].astype(str) + "_" + temp_df["generator"].astype(str)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=random_state,
        stratify=strat_temp,
    )

    train_df = train_df.assign(split_60_20_20="train")
    val_df = val_df.assign(split_60_20_20="val")
    test_df = test_df.assign(split_60_20_20="test")
    final_test_df = final_test_df.assign(split_60_20_20="final_test")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(out_path / "train.csv", index=False)
    val_df.to_csv(out_path / "val.csv", index=False)
    test_df.to_csv(out_path / "test.csv", index=False)
    final_test_df.to_csv(out_path / "final_test.csv", index=False)

    print("Bolme tamamlandi:")
    print(f"  train      : {len(train_df)}")
    print(f"  val        : {len(val_df)}")
    print(f"  test       : {len(test_df)}")
    print(f"  final_test : {len(final_test_df)}")


if __name__ == "__main__":
    main()
