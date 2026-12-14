from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

RAW = Path.home() / "Desktop" / "data" / "raw"
OUT = Path.home() / "Desktop" / "pairs_check"
SIZE = 224
MARGIN = 0.08
EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def prepare(path):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        mx, my = int(w * MARGIN), int(h * MARGIN)
        im = im.crop((mx, my, w - mx, h - my))
        return ImageOps.fit(im, (SIZE, SIZE), Image.LANCZOS)


def dhash(img):
    px = list(img.convert("L").resize((9, 8), Image.LANCZOS).tobytes())
    bits = 0
    for r in range(8):
        for c in range(8):
            bits = (bits << 1) | int(px[r * 9 + c] > px[r * 9 + c + 1])
    return bits


def short(item):
    s = "dev" if item[0] == "development" else "fin"
    return f"{s}/{item[1]}/{item[2].name}"


items = []
for s in ("development", "final_test"):
    for label_dir in ("REAL", "AI"):
        for f in sorted((RAW / s / label_dir).iterdir()):
            if f.name.startswith(".") or f.suffix.lower() not in EXTS:
                continue
            img = prepare(f)
            items.append((s, label_dir, f, img, dhash(img)))

pairs = []
for a in range(len(items)):
    for b in range(a + 1, len(items)):
        d = (items[a][4] ^ items[b][4]).bit_count()
        if d <= 3:
            pairs.append((d, items[a], items[b]))

OUT.mkdir(exist_ok=True)
for old in OUT.glob("*.jpg"):
    old.unlink()

pairs.sort(key=lambda p: (p[1][0] == p[2][0], p[0]))
for n, (d, a, b) in enumerate(pairs, 1):
    tag = "CROSS" if a[0] != b[0] else "ayni-set"
    print(f"{n:02d} {tag:8} uzaklik={d} | {short(a)} | {short(b)}")
    sheet = Image.new("RGB", (SIZE * 2 + 10, SIZE + 22), "white")
    sheet.paste(a[3], (0, 22))
    sheet.paste(b[3], (SIZE + 10, 22))
    draw = ImageDraw.Draw(sheet)
    draw.text((2, 4), short(a)[:36], fill="black")
    draw.text((SIZE + 12, 4), short(b)[:36], fill="black")
    sheet.save(OUT / f"{n:02d}_{tag}.jpg", quality=90)

print("toplam cift:", len(pairs), "| klasor:", OUT)
