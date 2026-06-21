from flask import Flask, request, jsonify, send_from_directory
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms
import os

app = Flask(__name__)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 2)

model_path = "artverify_model.pth"
checkpoint = torch.load(model_path, map_location=device)
model.load_state_dict(checkpoint["model_state_dict"])
classes = checkpoint["classes"]

model = model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

@app.route("/")
def home():
    return send_from_directory(".", "index.html")

@app.route("/style.css")
def css():
    return send_from_directory(".", "style.css")

@app.route("/script.js")
def js():
    return send_from_directory(".", "script.js")

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({"error": "No image selected"}), 400

    try:
        image = Image.open(file.stream).convert("RGB")
        image_tensor = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(image_tensor)
            probabilities = torch.softmax(output, dim=1)[0]

        ai_probability = round(probabilities[0].item() * 100, 2)
        human_probability = round(probabilities[1].item() * 100, 2)

        difference = abs(ai_probability - human_probability)

        if difference < 15:
            label = "Inconclusive"
            explanation = (
                "The model found mixed visual signals and could not make a confident "
                "classification. This can happen with polished digital artwork, "
                "illustration, anime-style art, or images outside the training dataset."
            )
        elif ai_probability >= 85:
            label = "Strong AI-generation signal"
            explanation = (
                "The model found strong visual similarity to AI-generated examples "
                "in its prototype training dataset."
            )
        elif ai_probability > human_probability:
            label = "Likely AI-generated"
            explanation = (
                "The model found more visual similarity to AI-generated examples "
                "than human-created examples in its prototype training dataset."
            )
        elif human_probability >= 85:
            label = "Strong human-created signal"
            explanation = (
                "The model found strong visual similarity to human-created examples "
                "in its prototype training dataset."
            )
        else:
            label = "Likely human-created"
            explanation = (
                "The model found more visual similarity to human-created examples "
                "than AI-generated examples in its prototype training dataset."
            )

        return jsonify({
            "ai_probability": ai_probability,
            "human_probability": human_probability,
            "label": label,
            "explanation": explanation
        })

    except Exception as error:
        return jsonify({"error": str(error)}), 500

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)