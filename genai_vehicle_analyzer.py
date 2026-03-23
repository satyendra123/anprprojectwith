from flask import Flask, request, jsonify
import base64
import cv2
import numpy as np
import json
import re
from google import genai
from google.genai import types

# ------------------- CONFIG -------------------
API_KEY = "AIzaSyBeypz1NNoDvw4Eikwlnf6g0AemeKE2cSs"
client = genai.Client(api_key=API_KEY)

app = Flask(__name__)

# ------------------- JSON EXTRACTION -------------------
def extract_json(text):
    try:
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            return json.loads(match.group(0))
    except Exception as e:
        pass
    return {
        "plate_verified": "UNKNOWN",
        "vehicle_color": "UNKNOWN",
        "vehicle_type": "UNKNOWN",
        "brand_model": "UNKNOWN",
        "confidence": "LOW",
        "notes": "Failed to parse Gemini response"
    }

# ------------------- VEHICLE ANALYSIS -------------------
def analyze_vehicle(frame, detected_plate):
    # Encode frame to base64
    _, buf = cv2.imencode(".jpg", frame)
    img_b64 = base64.b64encode(buf).decode()

    prompt = f"""
You are an automated vehicle vision system used in traffic surveillance.

The OCR system detected this plate: {detected_plate}

From the image, strictly analyze and return ONLY JSON in this format:

{{
  "plate_verified": "...",
  "vehicle_color": "...",
  "vehicle_type": "...",
  "brand_model": "...",
  "confidence": "HIGH/MEDIUM/LOW",
  "notes": "any observation"
}}

Rules:
- Verify the number plate from the image.
- Detect vehicle color.
- Detect vehicle type: bus, truck, tractor, jeep, van, suv, sedan, motorcycle.
- Detect brand/model if visible.
- NO explanations.
- NO extra text.
- ONLY JSON.
"""

    # Make the correct SDK call
    response = client.models.generate_content(
        model="gemini-2.5-flash",  # or any supported model
        contents=[
            prompt,
            types.Part.from_bytes(data=buf.tobytes(), mime_type="image/jpeg")
        ],
        config=types.GenerateContentConfig(response_mime_type="application/json")
    )

    # response.text contains all generated text
    return extract_json(response.text)

# ------------------- FLASK ROUTE -------------------
@app.route("/analyze", methods=["POST"])
def analyze():
    if "image" not in request.files or "plate" not in request.form:
        return jsonify({"error": "Missing image or plate"}), 400
    file = request.files["image"]
    plate = request.form["plate"]

    # Read image into OpenCV
    img_bytes = file.read()
    nparr = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    result = analyze_vehicle(frame, plate)
    return jsonify({"result": result})

if __name__ == "__main__":
    app.run(port=5000)
