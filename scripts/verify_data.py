import csv
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

OUT = Path("data")
with open(OUT / "metadata.csv") as fh:
    rows = list(csv.DictReader(fh))
print("toplam:", len(rows))

print("== bolme sayilari (bolme, sinif)")
for k, v in sorted(Counter((r["split"], r["label"]) for r in rows).items()):
    print(k, v)

print("== uretici dagilimi (bolme, sinif, uretici)")
for k, v in sorted(Counter((r["split"], r["label"], r["generator"]) for r in rows).items()):
    print(k, v)

problems = 0
sizes = defaultdict(list)
hashes = []
for r in rows:
    p = OUT / r["file"]
    if not p.exists():
        print("YOK:", p)
        problems += 1
        continue
    with Image.open(p) as im:
        if im.size != (224, 224) or im.format != "JPEG":
            print("BOYUT/FORMAT:", p, im.size, im.format)
            problems += 1
        px = im.convert("L").resize((9, 8), Image.LANCZOS).tobytes()
    bits = 0
    for rr in range(8):
        for cc in range(8):
            bits = (bits << 1) | int(px[rr * 9 + cc] > px[rr * 9 + cc + 1])
    sizes[(r["label"], r["generator"])].append(p.stat().st_size)
    hashes.append((r, bits))

for k, v in Counter((r["label"], r["original_name"]) for r in rows).items():
    if v > 1:
        print("AYNI ORIJINAL AD BIRDEN FAZLA:", k, v)
        problems += 1

leak = 0
for i in range(len(hashes)):
    for j in range(i + 1, len(hashes)):
        a, ha = hashes[i]
        b, hb = hashes[j]
        if a["label"] != b["label"] or a["split"] == b["split"]:
            continue
        if (ha ^ hb).bit_count() <= 3:
            print("SIZINTI?", a["file"], "|", b["file"])
            leak += 1

print("== ortalama dosya boyutu KB (sinif, uretici)")
for k in sorted(sizes):
    print(k, round(sum(sizes[k]) / len(sizes[k]) / 1024, 1))

print("== ozet: sorun", problems, "| bolmeler arasi benzer cift", leak)
