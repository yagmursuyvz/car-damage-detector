import glob
import os

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score

csv_files = glob.glob("artifacts/**/val_scores.csv", recursive=True)

if not csv_files:
    print("Hata: artifacts klasorunde val_scores.csv bulunamadi!")
else:
    for csv_path in csv_files:
        df = pd.read_csv(csv_path)
        print(f"--- Incelenen Dosya: {csv_path} ---")
        print("Sutunlar:", list(df.columns))
        print("Ilk 3 satir:\n", df.head(3), "\n")

        cols = [c.lower() for c in df.columns]

        # Gercek etiket sutununu bul
        true_candidates = ["y_true", "label", "target", "true", "gt", "class"]
        true_col = next((df.columns[cols.index(c)] for c in true_candidates if c in cols), None)

        # AI olasilik sutununu bul
        prob_candidates = ["y_prob", "prob", "ai_prob", "prob_1", "score", "pred_prob", "p_ai"]
        prob_col = next((df.columns[cols.index(c)] for c in prob_candidates if c in cols), None)

        if true_col is None or prob_col is None:
            print(
                f"UYARI: Sutun isimleri otomatik eslesmedi ({list(df.columns)}). Lutfen sutun adlarini kontrol edin.\n"
            )
            continue

        y_true = df[true_col].values
        y_prob = df[prob_col].values

        # Eger etiketler metin ise ('ai', 'real' vb.) 1 ve 0'a cevir
        if y_true.dtype == object or isinstance(y_true[0], str):
            y_true = np.array(
                [
                    1 if str(v).lower() in ["1", "ai", "fake", "synthetic", "yes", "true"] else 0
                    for v in y_true
                ]
            )
        else:
            y_true = y_true.astype(int)

        y_prob = y_prob.astype(float)

        auc = roc_auc_score(y_true, y_prob)
        thresholds = np.sort(np.unique(y_prob))[::-1]

        best_thresh = None
        best_metrics = None

        # En az 54 AI yakalama (TP >= 54) hedefi
        for thresh in thresholds:
            y_pred = (y_prob >= thresh).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
            if tp >= 54:
                best_thresh = thresh
                best_metrics = (tn, fp, fn, tp)
                break

        model_name = os.path.basename(os.path.dirname(os.path.dirname(csv_path)))
        tn, fp, fn, tp = best_metrics

        print(f"=== MODEL: {model_name} ===")
        print(f"Kullanilan Sutunlar : Gercek='{true_col}', Olasilik='{prob_col}'")
        print(f"ROC-AUC Skoru       : {auc:.4f}")
        print(f"Secilen Yeni Esik   : {best_thresh:.4f}")
        print(f"Yakalanan AI (TP)   : {tp} / {tp + fn} (Kacan: {fn})")
        print(f"Yanlis Alarm (FP)   : {fp} / {tn + fp} (Dogru Gercek: {tn})")
        print("=" * 45 + "\n")
