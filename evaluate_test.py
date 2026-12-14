import os

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# Secilen model klasoru ve val setinden kilitlenen esik
MODEL_DIR = os.path.join("artifacts", "resnet18", "73744160b09c48acae6a09e75b3d66e9")
LOCKED_THRESHOLD = 0.4947

print("=== FINAL TEST DEGERLENDIRMESI: resnet18 ===")
print(f"Klasor           : {MODEL_DIR}")
print(f"Kilitlenen Esik  : {LOCKED_THRESHOLD}\n")

# Klasor icindeki dosyalari listele
if not os.path.exists(MODEL_DIR):
    print(f"Hata: {MODEL_DIR} klasoru bulunamadi!")
    raise SystemExit(1)

all_files = os.listdir(MODEL_DIR)
print("Klasordeki dosyalar:", all_files, "\n")

# test_scores.csv (veya icinde 'test' gecen csv) dosyasini ara
test_csvs = [f for f in all_files if "test" in f.lower() and f.endswith(".csv")]

if not test_csvs:
    print("UYARI: Hazir 'test_scores.csv' bulunamadi.")
    print(
        "Klasordeki model agirlik dosyasi (.pt / .pth) ile test seti uzerinde tahmin almaniz gerekiyor."
    )
    print(
        "Eger test tahmini ureten scriptinizin adini veya klasor yapisini paylasirsaniz o kodu da hazirlayabilirim."
    )
    raise SystemExit(0)

test_csv_path = os.path.join(MODEL_DIR, test_csvs[0])
df = pd.read_csv(test_csv_path)

cols = [c.lower() for c in df.columns]
true_candidates = ["y_true", "label", "target", "true", "gt", "class"]
prob_candidates = ["y_prob", "prob", "ai_prob", "prob_1", "score", "pred_prob", "p_ai"]

true_col = next((df.columns[cols.index(c)] for c in true_candidates if c in cols), None)
prob_col = next((df.columns[cols.index(c)] for c in prob_candidates if c in cols), None)

if true_col is None or prob_col is None:
    print(f"Hata: Sutun isimleri eslesmedi -> {list(df.columns)}")
    raise SystemExit(1)

y_true = df[true_col].values
if y_true.dtype == object or isinstance(y_true[0], str):
    y_true = np.array(
        [
            1 if str(v).lower() in ["1", "ai", "fake", "synthetic", "yes", "true"] else 0
            for v in y_true
        ]
    )
else:
    y_true = y_true.astype(int)

y_prob = df[prob_col].values.astype(float)
y_pred = (y_prob >= LOCKED_THRESHOLD).astype(int)

# Metrikler
auc = roc_auc_score(y_true, y_prob)
acc = accuracy_score(y_true, y_pred)
prec = precision_score(y_true, y_pred)
rec = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)
tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

print(f"--- TEST SETI SONUCLARI ({test_csvs[0]}) ---")
print(f"Toplam Test Ornegi  : {len(y_true)} (AI: {tp + fn}, Gercek: {tn + fp})")
print(f"ROC-AUC             : {auc:.4f}")
print(f"Accuracy (Dogruluk) : {acc * 100:.2f}%")
print(f"Precision (Kesinlik): {prec * 100:.2f}%")
print(f"Recall (Duyarlilik) : {rec * 100:.2f}%")
print(f"F1-Skoru            : {f1:.4f}")
print("-" * 45)
print("KARMAŞIKLIK MATRİSİ (Confusion Matrix):")
print(f"  Dogru AI (TP)     : {tp} / {tp + fn}  (Kacan AI [FN]: {fn})")
print(f"  Dogru Gercek (TN) : {tn} / {tn + fp}  (Yanlis Alarm [FP]: {fp})")
print("-" * 45)

# Hatali tahmin edilen dosyalari listele (varsa)
file_col = next(
    (df.columns[cols.index(c)] for c in ["file", "filename", "path", "image"] if c in cols), None
)
if file_col is not None:
    df["pred"] = y_pred
    df["true_num"] = y_true
    errors = df[df["pred"] != df["true_num"]]
    print(f"\nHatali Siniflandirilan Gorseller ({len(errors)} adet):")
    for _, row in errors.iterrows():
        gercek = "AI" if row["true_num"] == 1 else "Gercek"
        tahmin = "AI" if row["pred"] == 1 else "Gercek"
        print(
            f"  - {row[file_col]} | Gercek: {gercek} -> Tahmin: {tahmin} (p_ai={row[prob_col]:.4f})"
        )
