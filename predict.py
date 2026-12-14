import sys
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

ROOT = Path(__file__).resolve().parent
WEIGHTS_PATH = (
    ROOT
    / "artifacts"
    / "resnet18"
    / "73744160b09c48acae6a09e75b3d66e9"
    / "best_resnet18.pt"
)
LOCKED_THRESHOLD = 0.4947


@torch.inference_mode()
def predict_image(image_path_str: str):
    img_path = Path(image_path_str)
    if not img_path.exists():
        print(f"Hata: Gorsel bulunamadi -> {img_path}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = ResNet18_Weights.DEFAULT
    transform = weights.transforms()

    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(
        torch.load(WEIGHTS_PATH, map_location=device, weights_only=True)
    )
    model.to(device)
    model.eval()

    with Image.open(img_path) as im:
        x = transform(im.convert("RGB")).unsqueeze(0).to(device)

    logits = model(x)
    probs = logits.softmax(dim=1)[0]
    p_real = float(probs[0])
    p_ai = float(probs[1])

    is_ai = p_ai >= LOCKED_THRESHOLD
    karar = "YAPAY ZEKA (AI)" if is_ai else "GERCEK FOTOGRAF"

    print("\n" + "=" * 45)
    print(f"Dosya         : {img_path.name}")
    print(f"Karar         : {karar}")
    print(f"AI Olasiligi  : %{p_ai * 100:.2f} (Skor: {p_ai:.4f})")
    print(f"Gercek Skoru  : %{p_real * 100:.2f} (Skor: {p_real:.4f})")
    print(f"Kilitli Esik  : {LOCKED_THRESHOLD:.4f}")
    print("=" * 45 + "\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Kullanim: python predict.py "fotograf_yolu.jpg"')
    else:
        predict_image(sys.argv[1])