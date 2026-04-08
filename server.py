from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
from PIL import Image
import os
import boto3

app = Flask(__name__)
CORS(app)

# ================= AWS CONFIG =================
dynamodb = boto3.resource(
    'dynamodb',
    region_name='ap-southeast-2',
    aws_access_key_id='AKIASIC3RSKPFPTXGB2Y',
    aws_secret_access_key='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'
)

table = dynamodb.Table('users')

# ================= LOAD MODEL =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "plant_disease_model_inference.keras")

print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH, compile=False)
print("Model loaded!")

# ================= CLASS NAMES =================
class_names = [
    'Pepper__bell___Bacterial_spot',
    'Pepper__bell___healthy',
    'Potato___Early_blight',
    'Potato___Late_blight',
    'Potato___healthy',
    'Tomato___Bacterial_spot',
    'Tomato___Early_blight',
    'Tomato___Late_blight',
    'Tomato___Leaf_Mold',
    'Tomato___Septoria_leaf_spot',
    'Tomato___Spider_mites_Two_spotted_spider_mite',
    'Tomato___Target_Spot',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
    'Tomato___Tomato_mosaic_virus',
    'Tomato___healthy'
]

# ================= HOME PAGE =================
@app.route("/")
def home():
    with open("login.html", "r", encoding="utf-8") as f:
        return f.read()
    
# ================= LOGIN PAGE =================
@app.route("/login.html")
def login_page():
    with open("login.html", "r", encoding="utf-8") as f:
        return f.read()

# ================= REGISTER PAGE =================
@app.route("/register.html")
def register_page():
    with open("register.html", "r", encoding="utf-8") as f:
        return f.read()

# ================= DASHBOARD =================
# ================= DASHBOARD =================
@app.route("/index.html")
def dashboard():
    return open(os.path.join(BASE_DIR, "index.html"), encoding="utf-8").read()

# ================= LEAF PAGE =================
@app.route("/leafindex.html")
def leaf_page():
    with open("leafindex.html", "r", encoding="utf-8") as f:
        return f.read()

# ================= REGISTER =================
@app.route("/register", methods=["POST"])
def register():
    try:
        data = request.json
        email = data.get("email")

        response = table.get_item(Key={"email": email})

        if "Item" in response:
            return jsonify({"error": "User already exists"}), 400

        table.put_item(
            Item={
                "email": email,
                "name": data.get("name"),
                "phone": data.get("phone"),
                "village": data.get("village"),
                "district": data.get("district"),
                "role": data.get("role"),
                "password": data.get("password")
            }
        )

        return jsonify({"message": "Registered successfully"}), 200

    except Exception as e:
        print("🔥 REGISTER ERROR:", e)
        return jsonify({"error": "Server error"}), 500


# ================= LOGIN =================
@app.route("/login", methods=["POST"])
def login():
    try:
        data = request.json
        email = data.get("email")
        password = data.get("password")

        response = table.get_item(Key={"email": email})

        if "Item" not in response:
            return jsonify({"error": "User not found"}), 404

        user = response["Item"]

        if user.get("password") != password:
            return jsonify({"error": "Invalid password"}), 401

        return jsonify({
            "message": "Login successful",
            "name": user.get("name", "User")
        }), 200

    except Exception as e:
        print("🔥 LOGIN ERROR:", e)
        return jsonify({"error": "Server error"}), 500


# ================= AI PREDICTION =================
@app.route("/predict", methods=["POST"])
def predict():
    try:
        if "image" not in request.files:
            return jsonify({"error": "No image received"}), 400

        file = request.files["image"]
        image = Image.open(file).convert("RGB")

        img = image.resize((224, 224))
        img_array = np.array(img, dtype=np.float32) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        pred = model.predict(img_array)
        idx = int(np.argmax(pred))
        confidence = float(np.max(pred) * 100)
        label = class_names[idx]

        return jsonify({
            "prediction": label,
            "confidence": round(confidence, 2)
        })

    except Exception as e:
        print("🔥 PREDICT ERROR:", e)
        return jsonify({"error": "Prediction failed"}), 500


# ================= RUN =================
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)