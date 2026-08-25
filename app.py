"""
AgriTech - Advanced Smart Farming Platform
Flask Backend | ESP32 Integration | ML Crop Recommendation | Disease Detection
Real ML Model: leaf_model.keras (TensorFlow/Keras) for disease detection
"""
from flask import Flask, render_template, request, jsonify, redirect, url_for, session, flash
import joblib, numpy as np, os, json, random, datetime, sqlite3
from PIL import Image
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.secret_key = "agritech_secret_2024"
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

# ── Load ML Models ────────────────────────────────────────────────────────────
BASE = os.path.dirname(__file__)
MODEL_DIR = os.path.join(BASE, 'models')

# Crop recommendation models (existing)
crop_model = joblib.load(os.path.join(MODEL_DIR, 'crop_model.pkl'))
scaler     = joblib.load(os.path.join(MODEL_DIR, 'scaler.pkl'))
le         = joblib.load(os.path.join(MODEL_DIR, 'label_encoder.pkl'))

# ── Load Real Leaf Disease Detection Model (TensorFlow/Keras) ─────────────────
leaf_model = None
leaf_class_indices = {}  # e.g. {"Bacterial_spot": 0, ...}

def load_leaf_model():
    global leaf_model, leaf_class_indices
    try:
        from tensorflow.keras.models import load_model
        leaf_model_path = os.path.join(MODEL_DIR, 'leaf_model', 'leaf_model.keras')
        leaf_model = load_model(leaf_model_path)
        idx_path = os.path.join(MODEL_DIR, 'leaf_model', 'leaf_class_indices.json')
        with open(idx_path, 'r') as f:
            leaf_class_indices = json.load(f)
        print("[AgriTech] ✅ Leaf disease ML model loaded successfully.")
        print(f"[AgriTech]    Classes: {list(leaf_class_indices.keys())}")
    except Exception as e:
        print(f"[AgriTech] ⚠️  Could not load leaf model: {e}")
        leaf_model = None

load_leaf_model()

# ── Database ──────────────────────────────────────────────────────────────────
DB_PATH = os.path.join(BASE, 'agritech.db')

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS sensor_data (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        nitrogen REAL, phosphorus REAL, potassium REAL,
        temperature REAL, humidity REAL, soil_ph REAL,
        rainfall REAL, ec REAL, soil_moisture REAL,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    )''')
    c.execute('''CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE, password TEXT, role TEXT DEFAULT 'farmer',
        email TEXT, phone TEXT, farm_name TEXT,
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP
    )''')
    c.execute('''CREATE TABLE IF NOT EXISTS admin_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        action TEXT, user TEXT, timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    )''')
    c.execute('''CREATE TABLE IF NOT EXISTS market_rates (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        crop TEXT, min_price REAL, max_price REAL, modal_price REAL,
        market TEXT, state TEXT, date TEXT
    )''')
    # Insert default admin
    try:
        c.execute("INSERT INTO users (username,password,role) VALUES ('admin','admin123','admin')")
    except: pass
    # Seed market rates
    crops_market = [
        ('Rice','Pune'),('Wheat','Nagpur'),('Maize','Amravati'),('Onion','Nashik'),
        ('Tomato','Mumbai'),('Potato','Kolhapur'),('Soybean','Yavatmal'),
        ('Cotton','Akola'),('Sugarcane','Solapur'),('Jowar','Aurangabad'),
        ('Bajra','Latur'),('Turmeric','Sangli'),('Chilli','Wardha'),
        ('Banana','Jalgaon'),('Mango','Ratnagiri')
    ]
    c.execute("SELECT COUNT(*) FROM market_rates")
    if c.fetchone()[0] == 0:
        today = datetime.date.today().strftime('%Y-%m-%d')
        for crop, market in crops_market:
            base_p = random.randint(1000, 5000)
            c.execute("INSERT INTO market_rates VALUES (NULL,?,?,?,?,?,'Maharashtra',?)",
                      (crop, base_p*0.9, base_p*1.1, base_p, market, today))
    conn.commit()
    conn.close()

init_db()

# ── In-memory latest sensor snapshot ─────────────────────────────────────────
latest_sensor = {
    "nitrogen": 0, "phosphorus": 0, "potassium": 0,
    "temperature": 0, "humidity": 0, "soil_ph": 0,
    "rainfall": 0, "ec": 0, "soil_moisture": 0,
    "timestamp": "—"
}

# ── Disease info dictionary (maps model class name → description & remedy) ────
DISEASE_INFO = {
    "Bacterial_spot": {
        "desc": "Bacterial Spot: Small, dark, water-soaked spots on leaves and fruits caused by Xanthomonas bacteria.",
        "remedy": "Use disease-free seeds. Apply copper-based sprays (copper hydroxide). Avoid overhead watering. Disinfect tools between plants.",
        "severity": "Moderate",
        "color": "#e74c3c"
    },
    "Early_blight": {
        "desc": "Early Blight: Dark brown spots with concentric rings (target-like) caused by Alternaria solani fungus.",
        "remedy": "Apply Mancozeb or Chlorothalonil fungicide. Remove infected lower leaves. Avoid leaf wetness. Rotate crops.",
        "severity": "Moderate",
        "color": "#8e44ad"
    },
    "Late_blight": {
        "desc": "Late Blight: Dark, water-soaked lesions on leaves and stems caused by Phytophthora infestans. Very destructive.",
        "remedy": "Apply Metalaxyl or copper-based fungicide immediately. Remove and destroy infected plants. Ensure good drainage. Avoid planting in wet weather.",
        "severity": "High",
        "color": "#2c3e50"
    },
    "Leaf_mold": {
        "desc": "Leaf Mold: Pale green/yellow spots on upper leaf surface with olive-green mold on underside. Caused by Passalora fulva.",
        "remedy": "Improve greenhouse ventilation. Apply Chlorothalonil fungicide. Reduce humidity below 85%. Increase sunlight exposure.",
        "severity": "Moderate",
        "color": "#27ae60"
    },
    "Septerial_leaf_spot": {
        "desc": "Septorial Leaf Spot: Small circular spots with dark borders and light centers caused by Septoria lycopersici fungus.",
        "remedy": "Remove infected leaves immediately. Apply fungicide (Mancozeb/Copper). Remove lower leaves to improve air circulation.",
        "severity": "Low",
        "color": "#d35400"
    },
    "Tomato_healthy": {
        "desc": "Plant is Healthy! No disease detected. Leaves are green and show no signs of infection.",
        "remedy": "Keep monitoring regularly. Maintain proper irrigation, fertilization and pest management to stay healthy.",
        "severity": "None",
        "color": "#2ecc71"
    }
}

# ── Real ML-based Disease Detection ──────────────────────────────────────────
def detect_disease_ml(image_path):
    """Use real leaf_model.keras for disease detection."""
    try:
        if leaf_model is None:
            return detect_disease_fallback(image_path)

        # Build reverse index: index → class name
        idx_to_class = {v: k for k, v in leaf_class_indices.items()}

        # Preprocess image exactly as during training
        img = Image.open(image_path).convert('RGB')
        img = img.resize((224, 224))
        arr = np.array(img, dtype=np.float32) / 255.0
        arr = np.expand_dims(arr, axis=0)   # shape: (1, 224, 224, 3)

        # Predict
        predictions = leaf_model.predict(arr, verbose=0)   # shape: (1, num_classes)
        probs = predictions[0]

        class_index = int(np.argmax(probs))
        confidence  = round(float(np.max(probs)) * 100, 1)
        class_name  = idx_to_class.get(class_index, "Unknown")

        info = DISEASE_INFO.get(class_name, {
            "desc": "Disease detected. Consult agricultural expert.",
            "remedy": "Isolate the plant and consult your local agricultural officer.",
            "severity": "Unknown",
            "color": "#e74c3c"
        })

        # Build top-3 predictions for extra detail
        top3_idx = np.argsort(probs)[-3:][::-1]
        top3 = [
            {"disease": idx_to_class.get(int(i), "Unknown").replace("_", " "),
             "confidence": round(float(probs[i]) * 100, 1)}
            for i in top3_idx
        ]

        return {
            "disease":     class_name.replace("_", " "),
            "confidence":  confidence,
            "description": info["desc"],
            "remedy":      info["remedy"],
            "severity":    info["severity"],
            "color":       info["color"],
            "top3":        top3,
            "model":       "keras"
        }

    except Exception as e:
        print(f"[AgriTech] ML detection error: {e}")
        return {
            "disease":     "Detection Error",
            "confidence":  0,
            "description": f"Error processing image: {str(e)}",
            "remedy":      "Please re-upload a clear leaf image.",
            "severity":    "—",
            "color":       "#e74c3c",
            "top3":        [],
            "model":       "error"
        }

def detect_disease_fallback(image_path):
    """Called when ML model is NOT loaded — returns clear error (no color guessing)."""
    return {
        "disease": "Model Not Loaded",
        "confidence": 0,
        "description": "TensorFlow/Keras leaf disease model is not loaded. Please install TensorFlow: pip install tensorflow",
        "remedy": "Run: pip install tensorflow  then restart the server.",
        "severity": "—",
        "color": "#e74c3c",
        "top3": [],
        "model": "not_loaded"
    }

# ════════════════════════════════════════════════════════════════════════════
#  ROUTES
# ════════════════════════════════════════════════════════════════════════════

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/dashboard')
def dashboard():
    conn = get_db()
    rows = conn.execute("SELECT * FROM sensor_data ORDER BY id DESC LIMIT 20").fetchall()
    conn.close()
    history = [dict(r) for r in reversed(rows)]
    return render_template('dashboard.html', latest=latest_sensor, history=history)

@app.route('/crop-recommendation')
def crop_recommendation():
    return render_template('crop_recommendation.html')

@app.route('/disease-detection')
def disease_detection():
    model_status = "loaded" if leaf_model is not None else "not_loaded"
    return render_template('disease_detection.html', model_status=model_status)

@app.route('/market-rates')
def market_rates():
    conn = get_db()
    rates = conn.execute("SELECT * FROM market_rates ORDER BY crop").fetchall()
    conn.close()
    return render_template('market_rates.html', rates=[dict(r) for r in rates])

@app.route('/weather')
def weather():
    return render_template('weather.html')

@app.route('/soil-analysis')
def soil_analysis():
    conn = get_db()
    rows = conn.execute("SELECT * FROM sensor_data ORDER BY id DESC LIMIT 50").fetchall()
    conn.close()
    return render_template('soil_analysis.html', data=[dict(r) for r in rows])

@app.route('/farm-management')
def farm_management():
    return render_template('farm_management.html')

@app.route('/crop-calendar')
def crop_calendar():
    return render_template('crop_calendar.html')

@app.route('/schemes')
def schemes():
    return render_template('schemes.html')

@app.route('/irrigation')
def irrigation():
    return render_template('irrigation.html')

@app.route('/pest-control')
def pest_control():
    return render_template('pest_control.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

# ── Admin Routes ──────────────────────────────────────────────────────────────
@app.route('/admin')
def admin():
    if session.get('role') != 'admin':
        return redirect(url_for('admin_login'))
    conn = get_db()
    users   = conn.execute("SELECT * FROM users").fetchall()
    sensors = conn.execute("SELECT * FROM sensor_data ORDER BY id DESC LIMIT 10").fetchall()
    logs    = conn.execute("SELECT * FROM admin_logs ORDER BY id DESC LIMIT 20").fetchall()
    conn.close()
    return render_template('admin.html',
        users=[dict(u) for u in users],
        sensors=[dict(s) for s in sensors],
        logs=[dict(l) for l in logs])

@app.route('/admin/login', methods=['GET','POST'])
def admin_login():
    if request.method == 'POST':
        u, p = request.form.get('username'), request.form.get('password')
        conn = get_db()
        user = conn.execute("SELECT * FROM users WHERE username=? AND password=?", (u,p)).fetchone()
        conn.close()
        if user and user['role'] == 'admin':
            session['user'] = u; session['role'] = 'admin'
            return redirect(url_for('admin'))
        flash('Invalid credentials')
    return render_template('admin_login.html')

@app.route('/admin/logout')
def admin_logout():
    session.clear()
    return redirect(url_for('index'))

@app.route('/admin/users')
def admin_users():
    if session.get('role') != 'admin':
        return redirect(url_for('admin_login'))
    conn = get_db()
    users = conn.execute("SELECT * FROM users ORDER BY id").fetchall()
    conn.close()
    return render_template('admin_users.html', users=[dict(u) for u in users])

@app.route('/admin/users/add', methods=['POST'])
def admin_add_user():
    if session.get('role') != 'admin':
        return jsonify({"status": "error", "msg": "Unauthorized"}), 403
    data  = request.get_json(force=True)
    uname = data.get('username', '').strip()
    pwd   = data.get('password', '').strip()
    role  = data.get('role', 'farmer')
    email = data.get('email', '')
    if not uname or not pwd:
        return jsonify({"status": "error", "msg": "Username and password required"}), 400
    try:
        conn = get_db()
        conn.execute("INSERT INTO users (username,password,role,email) VALUES (?,?,?,?)", (uname, pwd, role, email))
        conn.commit(); conn.close()
        return jsonify({"status": "ok", "msg": f"User '{uname}' added successfully"})
    except sqlite3.IntegrityError:
        return jsonify({"status": "error", "msg": "Username already exists"}), 400
    except Exception as e:
        return jsonify({"status": "error", "msg": str(e)}), 500

@app.route('/admin/users/delete/<int:uid>', methods=['POST'])
def admin_delete_user(uid):
    if session.get('role') != 'admin':
        return jsonify({"status": "error", "msg": "Unauthorized"}), 403
    conn = get_db()
    user = conn.execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone()
    if not user:
        conn.close(); return jsonify({"status": "error", "msg": "User not found"}), 404
    if user['role'] == 'admin':
        conn.close(); return jsonify({"status": "error", "msg": "Cannot delete admin user"}), 400
    conn.execute("DELETE FROM users WHERE id=?", (uid,))
    conn.commit(); conn.close()
    return jsonify({"status": "ok"})

@app.route('/admin/sensors')
def admin_sensors():
    if session.get('role') != 'admin':
        return redirect(url_for('admin_login'))
    conn = get_db()
    sensors = conn.execute("SELECT * FROM sensor_data ORDER BY id DESC LIMIT 100").fetchall()
    total   = conn.execute("SELECT COUNT(*) as cnt FROM sensor_data").fetchone()['cnt']
    conn.close()
    return render_template('admin_sensors.html', sensors=[dict(s) for s in sensors], total=total)

@app.route('/admin/sensors/clear', methods=['POST'])
def admin_clear_sensors():
    if session.get('role') != 'admin':
        return jsonify({"status": "error", "msg": "Unauthorized"}), 403
    conn = get_db()
    conn.execute("DELETE FROM sensor_data")
    conn.commit(); conn.close()
    return jsonify({"status": "ok"})

# ════════════════════════════════════════════════════════════════════════════
#  API ROUTES
# ════════════════════════════════════════════════════════════════════════════

@app.route('/api/sensor-data', methods=['POST'])
def receive_sensor_data():
    """ESP32 posts sensor readings here"""
    global latest_sensor
    data = request.get_json(force=True)
    required = ['nitrogen','phosphorus','potassium','temperature','humidity','soil_ph','rainfall']
    for k in required:
        if k not in data:
            return jsonify({"status":"error","msg":f"Missing field: {k}"}), 400
    latest_sensor = {
        "nitrogen":     float(data.get('nitrogen', 0)),
        "phosphorus":   float(data.get('phosphorus', 0)),
        "potassium":    float(data.get('potassium', 0)),
        "temperature":  float(data.get('temperature', 0)),
        "humidity":     float(data.get('humidity', 0)),
        "soil_ph":      float(data.get('soil_ph', 0)),
        "rainfall":     float(data.get('rainfall', 0)),
        "ec":           float(data.get('ec', 0)),
        "soil_moisture":float(data.get('soil_moisture', 0)),
        "timestamp":    datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    conn = get_db()
    conn.execute('''INSERT INTO sensor_data
        (nitrogen,phosphorus,potassium,temperature,humidity,soil_ph,rainfall,ec,soil_moisture)
        VALUES (?,?,?,?,?,?,?,?,?)''',
        (latest_sensor['nitrogen'], latest_sensor['phosphorus'], latest_sensor['potassium'],
         latest_sensor['temperature'], latest_sensor['humidity'], latest_sensor['soil_ph'],
         latest_sensor['rainfall'], latest_sensor['ec'], latest_sensor['soil_moisture']))
    conn.commit()
    conn.close()
    return jsonify({"status": "ok", "received": latest_sensor})

@app.route('/api/latest-sensor')
def get_latest_sensor():
    """Dashboard polls this every 5 seconds"""
    return jsonify(latest_sensor)

@app.route('/api/sensor-history')
def sensor_history():
    conn = get_db()
    rows = conn.execute("SELECT * FROM sensor_data ORDER BY id DESC LIMIT 20").fetchall()
    conn.close()
    return jsonify([dict(r) for r in reversed(rows)])

@app.route('/api/predict-crop', methods=['POST'])
def predict_crop():
    data = request.get_json(force=True)
    try:
        features = np.array([[
            float(data['N']), float(data['P']), float(data['K']),
            float(data['temperature']), float(data['humidity']),
            float(data['ph']), float(data['rainfall'])
        ]])
        scaled = scaler.transform(features)
        pred   = crop_model.predict(scaled)[0]
        probas = crop_model.predict_proba(scaled)[0]
        top3_idx  = np.argsort(probas)[-3:][::-1]
        top3 = [{"crop": le.classes_[i], "confidence": round(probas[i]*100, 1)}
                for i in top3_idx]
        crop_name = le.inverse_transform([pred])[0]
        confidence= round(probas[pred]*100, 1)
        crop_info = CROP_INFO.get(crop_name, {})
        return jsonify({"status":"ok","crop":crop_name,"confidence":confidence,
                        "top3":top3,"info":crop_info})
    except Exception as e:
        return jsonify({"status":"error","msg":str(e)}), 400

@app.route('/api/detect-disease', methods=['POST'])
def api_detect_disease():
    if 'image' not in request.files:
        return jsonify({"status":"error","msg":"No image uploaded"}), 400
    f = request.files['image']
    if f.filename == '':
        return jsonify({"status":"error","msg":"No file selected"}), 400
    fname = secure_filename(f.filename)
    path  = os.path.join(app.config['UPLOAD_FOLDER'], fname)
    f.save(path)
    result = detect_disease_ml(path)
    result['status'] = 'ok'
    return jsonify(result)

@app.route('/api/model-status')
def model_status():
    return jsonify({
        "leaf_model_loaded": leaf_model is not None,
        "classes": list(leaf_class_indices.keys()) if leaf_class_indices else []
    })

@app.route('/api/market-rates')
def api_market_rates():
    conn = get_db()
    rates = conn.execute("SELECT * FROM market_rates").fetchall()
    conn.close()
    return jsonify([dict(r) for r in rates])

@app.route('/api/refresh-market-rates', methods=['POST'])
def refresh_market_rates():
    conn = get_db()
    today = datetime.date.today().strftime('%Y-%m-%d')
    conn.execute("UPDATE market_rates SET modal_price = modal_price * ? WHERE 1",
                 (round(random.uniform(0.95, 1.05), 3),))
    conn.execute("UPDATE market_rates SET date = ?", (today,))
    conn.commit()
    conn.close()
    return jsonify({"status":"ok"})

@app.route('/api/soil-advice', methods=['POST'])
def soil_advice():
    data = request.get_json(force=True)
    ph   = float(data.get('ph', 7))
    n    = float(data.get('N', 0))
    p    = float(data.get('P', 0))
    k    = float(data.get('K', 0))
    advice = []
    if ph < 6.0:   advice.append("🟡 Soil is acidic. Apply lime to raise pH.")
    elif ph > 7.5: advice.append("🟠 Soil is alkaline. Apply sulfur or gypsum.")
    else:          advice.append("🟢 Soil pH is optimal (6.0–7.5).")
    if n < 40:     advice.append("⚠️ Nitrogen low. Apply urea or DAP fertilizer.")
    elif n > 120:  advice.append("⚠️ Nitrogen excess. Reduce N application.")
    else:          advice.append("✅ Nitrogen level is good.")
    if p < 20:     advice.append("⚠️ Phosphorus low. Apply superphosphate.")
    else:          advice.append("✅ Phosphorus level is adequate.")
    if k < 30:     advice.append("⚠️ Potassium low. Apply MOP (Muriate of Potash).")
    else:          advice.append("✅ Potassium level is adequate.")
    return jsonify({"advice": advice})

# ── Crop information dictionary ───────────────────────────────────────────────
CROP_INFO = {
    "rice":         {"season":"Kharif (Jun–Nov)","water":"High","temp":"20–35°C","days":90,"icon":"🌾"},
    "wheat":        {"season":"Rabi (Oct–Mar)", "water":"Medium","temp":"12–25°C","days":120,"icon":"🌾"},
    "maize":        {"season":"Kharif (Jun–Oct)","water":"Medium","temp":"18–35°C","days":80,"icon":"🌽"},
    "chickpea":     {"season":"Rabi (Oct–Mar)", "water":"Low","temp":"15–30°C","days":100,"icon":"🫘"},
    "kidneybeans":  {"season":"Kharif (Jun–Sep)","water":"Medium","temp":"18–27°C","days":90,"icon":"🫘"},
    "pigeonpeas":   {"season":"Kharif (Jun–Oct)","water":"Low","temp":"20–32°C","days":150,"icon":"🫘"},
    "mothbeans":    {"season":"Kharif (Jul–Sep)","water":"Low","temp":"24–35°C","days":75,"icon":"🫘"},
    "mungbean":     {"season":"Kharif (Jun–Sep)","water":"Low","temp":"25–35°C","days":70,"icon":"🫘"},
    "blackgram":    {"season":"Kharif (Jun–Sep)","water":"Low","temp":"25–35°C","days":70,"icon":"🫘"},
    "lentil":       {"season":"Rabi (Oct–Mar)", "water":"Low","temp":"15–25°C","days":100,"icon":"🫘"},
    "pomegranate":  {"season":"Perennial",       "water":"Medium","temp":"25–38°C","days":180,"icon":"🍎"},
    "banana":       {"season":"Perennial",       "water":"High","temp":"22–35°C","days":300,"icon":"🍌"},
    "mango":        {"season":"Summer (Mar–Jun)","water":"Low","temp":"24–38°C","days":120,"icon":"🥭"},
    "grapes":       {"season":"Feb–May",          "water":"Medium","temp":"15–35°C","days":150,"icon":"🍇"},
    "watermelon":   {"season":"Summer (Mar–Jun)","water":"Medium","temp":"24–38°C","days":80,"icon":"🍉"},
    "muskmelon":    {"season":"Summer (Mar–Jun)","water":"Medium","temp":"25–38°C","days":80,"icon":"🍈"},
    "apple":        {"season":"Summer (Apr–Aug)","water":"Medium","temp":"5–20°C","days":150,"icon":"🍎"},
    "orange":       {"season":"Winter (Nov–Feb)","water":"Medium","temp":"15–35°C","days":270,"icon":"🍊"},
    "papaya":       {"season":"Perennial",       "water":"Medium","temp":"25–35°C","days":270,"icon":"🍈"},
    "coconut":      {"season":"Perennial",       "water":"High","temp":"25–38°C","days":365,"icon":"🥥"},
    "cotton":       {"season":"Kharif (Jun–Nov)","water":"Medium","temp":"25–35°C","days":150,"icon":"🌿"},
    "jute":         {"season":"Kharif (Mar–Jul)","water":"High","temp":"24–35°C","days":100,"icon":"🌿"},
    "coffee":       {"season":"Perennial",       "water":"High","temp":"16–28°C","days":270,"icon":"☕"},
}

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
