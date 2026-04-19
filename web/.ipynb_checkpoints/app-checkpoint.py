import os
import sys
from pathlib import Path

import torch
from flask import Flask, jsonify, render_template, request
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils import create_model, load_checkpoint, preprocess_pil_image  # noqa: E402


app = Flask(__name__, template_folder=str(PROJECT_ROOT / "web" / "templates"))

CHECKPOINT_PATH = os.getenv("CHECKPOINT_PATH", str(PROJECT_ROOT / "checkpoints" / "resnet60_se_best.pth"))
MODEL_TYPE = os.getenv("MODEL_TYPE", "se")
IMAGE_SIZE = int(os.getenv("IMAGE_SIZE", "224"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_inference_model():
    if not Path(CHECKPOINT_PATH).exists():
        return None

    model = create_model(MODEL_TYPE).to(DEVICE)
    checkpoint_meta = load_checkpoint(model, CHECKPOINT_PATH, DEVICE)
    model.eval()

    if isinstance(checkpoint_meta, dict) and checkpoint_meta.get("model_type"):
        model_type = checkpoint_meta["model_type"]
        if model_type != MODEL_TYPE:
            model = create_model(model_type).to(DEVICE)
            load_checkpoint(model, CHECKPOINT_PATH, DEVICE)
            model.eval()
    return model


model = load_inference_model()


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    global model

    if model is None:
        return (
            jsonify(
                {
                    "error": "Model checkpoint not found. Please train the model first or set CHECKPOINT_PATH.",
                }
            ),
            500,
        )

    if "image" not in request.files:
        return jsonify({"error": "No image file received."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename."}), 400

    try:
        image = Image.open(file.stream).convert("RGB")
        input_tensor = preprocess_pil_image(image, image_size=IMAGE_SIZE).to(DEVICE)
        with torch.no_grad():
            logits = model(input_tensor)
            probability = torch.sigmoid(logits)[0, 0].item()

        label = "fake" if probability >= 0.5 else "real"
        confidence = probability if label == "fake" else 1.0 - probability

        return jsonify(
            {
                "label": label,
                "probability": round(confidence, 6),
            }
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
