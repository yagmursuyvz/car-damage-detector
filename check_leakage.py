import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SPLITS_DIR = ROOT / "data" / "splits"
SPLITS = ["train", "val", "test"]


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def load_split(name: str):
    csv_path = SPLITS_DIR / f"{name}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Bulunamadi: {csv_path}")

    paths, basenames, hashes = set(), set(), {}
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            rel_path = row["resolved_path"].strip()
            full_path = ROOT / rel_path
            paths.add(rel_path)
            basenames.add(Path(rel_path).name)
            if full_path.exists():
                hashes[file_md5(full_path)] = rel_path
    return paths, basenames, hashes


def main():
    data = {name: load_split(name) for name in SPLITS}
    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    has_leakage = False

    print("=== VERI SIZINTISI (DATA LEAKAGE) KONTROLU ===\n")
    for s1, s2 in pairs:
        p1, b1, h1 = data[s1]
        p2, b2, h2 = data[s2]

        common_paths = p1 & p2
        common_names = b1 & b2
        common_hashes = set(h1.keys()) & set(h2.keys())

        print(f"[{s1.upper()} <-> {s2.upper()}]")
        print(f"  Ortak dosya yolu   : {len(common_paths)}")
        print(f"  Ortak dosya adi    : {len(common_names)}")
        print(f"  Ortak gorsel (MD5) : {len(common_hashes)}")

        if common_paths or common_names or common_hashes:
            has_leakage = True
            for h in list(common_hashes)[:5]:
                print(f"    -> Cakisan icerik: {h1[h]} == {h2[h]}")
        print("-" * 45)

    if not has_leakage:
        print(
            "\nSONUC: Hicbir kume arasinda dosya yolu, isim veya icerik cakismasi YOK."
        )
    else:
        print("\nUYARI: Yukaridaki kumeler arasinda veri sizintisi tespit edildi!")


if __name__ == "__main__":
    main()