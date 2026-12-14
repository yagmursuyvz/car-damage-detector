import csv
import io
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps

RAW = Path.home() / "Desktop" / "data" / "raw"
OUT = Path("data")
SIZE = 224
MARGIN = 0.08
SEED = 42
THRESH = 3
EXTS = {".jpg", ".jpeg", ".png", ".webp"}
EXPECTED = {
    ("real", "cardd"): 300,
    ("ai", "gemini"): 150,
    ("ai", "chatgpt"): 150,
}
SETS = ("development", "final_test")


def generator(path, label):
    if label == "real":
        return "cardd"
    name = path.name.lower()
    if name.startswith("gemini"):
        return "gemini"
    if name.startswith("ask-chat-image"):
        return "chatgpt"
    return "unknown"


def prepare(path):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        mx, my = int(w * MARGIN), int(h * MARGIN)
        im = im.crop((mx, my, w - mx, h - my))
        return ImageOps.fit(im, (SIZE, SIZE), Image.LANCZOS), (w, h)


def roundtrip(img):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=95)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def dhash(img):
    px = img.convert("L").resize((9, 8), Image.LANCZOS).tobytes()
    bits = 0
    for r in range(8):
        for c in range(8):
            bits = (bits << 1) | int(px[r * 9 + c] > px[r * 9 + c + 1])
    return bits


def short(it):
    tag = "dev" if it["set"] == "development" else "fin"
    return f"{tag}/{it['label']}/{it['path'].name}"


build = "--build" in sys.argv
allow_cross = "--allow-cross" in sys.argv

if any((OUT / d).exists() for d in ("real", "ai", "final_test", "metadata.csv")):
    sys.exit(
        "data/real, data/ai, data/final_test ya da metadata.csv zaten var. Once sil ya da tasi."
    )

items = []
for s in SETS:
    for label_dir in ("REAL", "AI"):
        folder = RAW / s / label_dir
        for f in sorted(folder.iterdir()):
            if f.name.startswith(".") or f.suffix.lower() not in EXTS:
                continue
            label = label_dir.lower()
            items.append({"set": s, "label": label, "gen": generator(f, label), "path": f})

counts = Counter((i["set"], i["label"], i["gen"]) for i in items)
print("== sayilar (bulunan / beklenen)")
for s in SETS:
    for (label, gen), n in EXPECTED.items():
        got = counts.get((s, label, gen), 0)
        flag = "" if got == n else "   <-- UYARI: sayi farkli"
        print(f"{s:12} {label:5} {gen:8} {got:4} / {n}{flag}")
unknown = [i for i in items if i["gen"] == "unknown"]
if unknown:
    sys.exit("Uretici taninamayan dosyalar: " + str([i["path"].name for i in unknown][:10]))

print("== gorseller isleniyor...")
for it in items:
    it["img"], it["size"] = prepare(it["path"])
    it["hash"] = dhash(roundtrip(it["img"]))

pairs = []
for a in range(len(items)):
    for b in range(a + 1, len(items)):
        if (items[a]["hash"] ^ items[b]["hash"]).bit_count() <= THRESH:
            pairs.append((a, b))

cross = [(a, b) for a, b in pairs if items[a]["set"] != items[b]["set"]]
print("== benzer cift sayisi:", len(pairs), "| development-final_test arasi:", len(cross))
for a, b in cross[:20]:
    print("  CROSS:", short(items[a]), "|", short(items[b]))

parent = list(range(len(items)))


def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def key_of(it):
    return (it["set"], it["label"], it["gen"])


same_key = 0
for a, b in pairs:
    if key_of(items[a]) == key_of(items[b]):
        parent[find(a)] = find(b)
        same_key += 1
print("== ayni set ve ayni uretici icinde gruplanan cift:", same_key)

if cross and not allow_cross:
    sys.exit("Cross cift var. Gozle bakip farkli dediysen --allow-cross ile calistir.")
if not build:
    sys.exit("Kontrol bitti. Olusturmak icin: --build ekle (cross cift varsa --allow-cross de).")

rng = random.Random(SEED)
clusters = defaultdict(list)
for idx, it in enumerate(items):
    clusters[find(idx)].append(it)
by_key = defaultdict(list)
for members in clusters.values():
    by_key[key_of(members[0])].append(members)

rows, made = [], Counter()
for key in sorted(by_key):
    s, label, gen = key
    groups = by_key[key]
    groups.sort(key=lambda g: g[0]["path"].name)
    if s == "development":
        rng.shuffle(groups)
        total = sum(len(g) for g in groups)
        n_val = round(total * 0.2)
        n_test = round(total * 0.2)
        parts = {"val": [], "test": [], "train": []}
        for g in groups:
            if len(parts["val"]) + len(g) <= n_val:
                parts["val"].extend(g)
            elif len(parts["test"]) + len(g) <= n_test:
                parts["test"].extend(g)
            else:
                parts["train"].extend(g)
    else:
        parts = {"final_test": [it for g in groups for it in g]}
    for split, part in parts.items():
        for it in part:
            made[key] += 1
            tag = "dev" if s == "development" else "fin"
            name = f"{label}_{gen}_{tag}_{made[key]:04d}.jpg"
            folder = OUT / "final_test" / label if s == "final_test" else OUT / label / split
            folder.mkdir(parents=True, exist_ok=True)
            it["img"].save(folder / name, "JPEG", quality=95)
            rows.append(
                [
                    str((folder / name).relative_to(OUT)),
                    it["path"].name,
                    s,
                    label,
                    gen,
                    split,
                    it["size"][0],
                    it["size"][1],
                ]
            )

with open(OUT / "metadata.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["file", "original_name", "set", "label", "generator", "split", "orig_w", "orig_h"])
    w.writerows(sorted(rows))

print("== olusturuldu")
for k, v in sorted(Counter((r[5], r[3], r[4]) for r in rows).items()):
    print(k, v)
