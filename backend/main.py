import os
import sys
import types
import time
import re
import shutil
import pickle
import numpy as np

# ============================================================
# KERAS 2.x / TENSORFLOW COMPATIBILITY SHIM FOR KERAS-VGGFACE
# ============================================================
if "keras.engine.topology" not in sys.modules:
    _topology = types.ModuleType("keras.engine.topology")
    try:
        from keras.utils import layer_utils as _layer_utils
        _topology.get_source_inputs = getattr(_layer_utils, "get_source_inputs", None)
    except Exception:
        pass

    if getattr(_topology, "get_source_inputs", None) is None:
        try:
            from tensorflow.keras.utils import get_source_inputs as _gsi
            _topology.get_source_inputs = _gsi
        except Exception:
            _topology.get_source_inputs = lambda x, **kwargs: [x]

    sys.modules["keras.engine.topology"] = _topology

if "keras.utils.data_utils" not in sys.modules:
    _data_utils = types.ModuleType("keras.utils.data_utils")
    try:
        from tensorflow.keras.utils import get_file as _gf
        _data_utils.get_file = _gf
    except Exception:
        try:
            from keras.utils import get_file as _gf
            _data_utils.get_file = _gf
        except Exception:
            pass
    sys.modules["keras.utils.data_utils"] = _data_utils

if "keras.utils.layer_utils" not in sys.modules:
    _layer_utils_mod = types.ModuleType("keras.utils.layer_utils")
    try:
        from tensorflow.keras.utils import get_source_inputs as _gsi
        _layer_utils_mod.get_source_inputs = _gsi
    except Exception:
        _layer_utils_mod.get_source_inputs = lambda x, **kwargs: [x]
    sys.modules["keras.utils.layer_utils"] = _layer_utils_mod


from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from PIL import Image
import cv2
from mtcnn import MTCNN
from keras_vggface.utils import preprocess_input
from keras_vggface.vggface import VGGFace
from werkzeug.utils import secure_filename
import gdown


# ============================================================
# PATH CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
DATA_DIR = os.path.join(PROJECT_DIR, "Data")
if not os.path.exists(DATA_DIR):
    DATA_DIR = os.path.join(PROJECT_DIR, "data")

EMBEDDING_PATH = os.path.join(BASE_DIR, "embedding.pkl")
FILENAMES_PATH = os.path.join(BASE_DIR, "filenames.pkl")
NORMALIZED_NPY = os.path.join(BASE_DIR, "normalized_embeddings.npy")

STATIC_DIR = os.path.join(BASE_DIR, "static")
UPLOAD_FOLDER = os.path.join(STATIC_DIR, "uploads")
MATCH_FOLDER = os.path.join(STATIC_DIR, "matches")
BACKEND_URL = os.environ.get("BACKEND_URL", "").rstrip("/")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(MATCH_FOLDER, exist_ok=True)


def get_base_url():
    """Resolve backend base URL dynamically from request or environment variable."""
    if BACKEND_URL:
        return BACKEND_URL
    try:
        host = request.host_url.rstrip("/")
        # Fix proto if behind reverse proxy
        proto = request.headers.get("X-Forwarded-Proto", "")
        if proto:
            host_no_proto = re.sub(r"^https?://", "", host)
            return f"{proto}://{host_no_proto}"
        return host
    except Exception:
        return "http://127.0.0.1:5000"


# ============================================================
# ENSURE REQUIRED FILES ARE PRESENT (FALLBACK IF NOT RUN IN BUILD)
# ============================================================

def download_from_gdrive(file_id, dest_path):
    """Download file from Google Drive if missing, compatible across gdown versions."""
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 1000:
        return
    print(f"Downloading {os.path.basename(dest_path)} from Google Drive...")
    url = f"https://drive.google.com/uc?id={file_id}"
    try:
        gdown.download(id=file_id, output=dest_path, quiet=False)
    except Exception:
        try:
            gdown.download(url=url, output=dest_path, quiet=False)
        except Exception as e:
            print(f"Warning: Failed to download {dest_path}: {e}")


# If build step didn't run download_data.py, ensure files exist
if not os.path.exists(NORMALIZED_NPY):
    download_from_gdrive("1YAR1DOUCF7BTkhrrDjRbWRVgDXJdg5AB", EMBEDDING_PATH)
download_from_gdrive("1SyTGMYqfWm5eKKIoLBO9kfDNCUh__U4v", FILENAMES_PATH)


# ============================================================
# FLASK & CORS CONFIGURATION
# ============================================================

app = Flask(
    __name__,
    static_folder=STATIC_DIR,
    static_url_path="/static"
)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MATCH_FOLDER"] = MATCH_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024  # 32MB max

# Enable global CORS with full permissive headers
CORS(
    app,
    resources={r"/*": {
        "origins": "*",
        "methods": ["GET", "POST", "OPTIONS", "HEAD"],
        "allow_headers": ["Content-Type", "Authorization", "X-Requested-With", "Accept"],
        "expose_headers": ["*"],
    }}
)


@app.after_request
def add_cors_headers(response):
    """Ensure CORS headers are attached to every response (including errors)."""
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS, HEAD"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization, X-Requested-With, Accept"
    return response


@app.errorhandler(Exception)
def handle_exception(e):
    """Catch-all error handler with valid CORS headers."""
    import traceback
    traceback.print_exc()
    response = jsonify({"error": str(e)})
    response.headers["Access-Control-Allow-Origin"] = "*"
    return response, 500


# ============================================================
# LOAD MODELS AND MEMORY-MAPPED EMBEDDINGS (ULTRA-LOW RAM)
# ============================================================

print("Initializing MTCNN detector...")
detector = MTCNN()

# Load Haar cascade as instant backup detector
haar_cascade = None
try:
    haar_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    if os.path.exists(haar_path):
        haar_cascade = cv2.CascadeClassifier(haar_path)
except Exception:
    pass

print("Loading VGGFace ResNet50 model...")
model = VGGFace(
    model="resnet50",
    include_top=False,
    input_shape=(224, 224, 3),
    pooling="avg"
)

print("Loading embeddings and filenames...")
with open(FILENAMES_PATH, "rb") as f:
    filenames = pickle.load(f)

# Use memory-mapped numpy matrix if available (0 MB RAM overhead)
if os.path.exists(NORMALIZED_NPY) and os.path.getsize(NORMALIZED_NPY) > 1000:
    normalized_features = np.load(NORMALIZED_NPY, mmap_mode="r")
    print(f"Memory-mapped {normalized_features.shape[0]} celebrity embeddings from disk.")
else:
    with open(EMBEDDING_PATH, "rb") as f:
        raw_features = pickle.load(f)
    matrix = np.array(raw_features, dtype=np.float32)
    del raw_features
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    matrix /= norms
    np.save(NORMALIZED_NPY, matrix)
    normalized_features = np.load(NORMALIZED_NPY, mmap_mode="r")
    del matrix
    print(f"Built and memory-mapped {normalized_features.shape[0]} embeddings.")



# ============================================================
# RESOLVE IMAGE PATH
# ============================================================

def resolve_image_path(image_path):
    if not image_path:
        return ""

    image_path_str = str(image_path).replace("\\", "/")

    if os.path.isabs(image_path_str) and os.path.isfile(image_path_str):
        return os.path.normpath(image_path_str)

    # Try direct join with PROJECT_DIR
    direct_path = os.path.normpath(os.path.join(PROJECT_DIR, image_path_str))
    if os.path.isfile(direct_path):
        return direct_path

    # Try case variants with Data/ and data/
    parts = image_path_str.split("/")
    if len(parts) >= 2:
        alt_data_upper = os.path.normpath(os.path.join(PROJECT_DIR, "Data", *parts[1:]))
        if os.path.isfile(alt_data_upper):
            return alt_data_upper
        alt_data_lower = os.path.normpath(os.path.join(PROJECT_DIR, "data", *parts[1:]))
        if os.path.isfile(alt_data_lower):
            return alt_data_lower

    # Try matching by celebrity folder and filename
    if len(parts) >= 2:
        folder_name = parts[-2]
        file_name = parts[-1]
        for base in [DATA_DIR, os.path.join(PROJECT_DIR, "Data"), os.path.join(PROJECT_DIR, "data")]:
            candidate = os.path.join(base, folder_name, file_name)
            if os.path.isfile(candidate):
                return candidate

    return direct_path


# ============================================================
# EXTRACT FACE FEATURES WITH FAST DOWNSCALING & FALLBACK
# ============================================================

def extract_features(img_path):
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"Unable to read uploaded image file: {os.path.basename(img_path)}")

    orig_h, orig_w = img.shape[:2]

    # Downscale high-resolution images to max 1024px for fast detection without RAM spikes
    max_dim = 1024
    if max(orig_h, orig_w) > max_dim:
        scale = max_dim / float(max(orig_h, orig_w))
        scaled_w = int(orig_w * scale)
        scaled_h = int(orig_h * scale)
        scaled_img = cv2.resize(img, (scaled_w, scaled_h), interpolation=cv2.INTER_AREA)
    else:
        scale = 1.0
        scaled_img = img

    results = []
    try:
        results = detector.detect_faces(scaled_img)
    except Exception as det_err:
        print(f"MTCNN warning: {det_err}")

    # Fallback to Haar Cascade if MTCNN did not detect a face
    if not results and haar_cascade is not None:
        gray = cv2.cvtColor(scaled_img, cv2.COLOR_BGR2GRAY)
        faces = haar_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        if len(faces) > 0:
            fx, fy, fw, fh = faces[0]
            results = [{"box": [int(fx), int(fy), int(fw), int(fh)]}]

    if not results:
        # If still no face detected, use center crop as fallback
        center_size = min(orig_w, orig_h)
        start_x = (orig_w - center_size) // 2
        start_y = (orig_h - center_size) // 2
        face = img[start_y:start_y + center_size, start_x:start_x + center_size]
    else:
        # Rescale bounding box back to original image dimensions
        x, y, width, height = results[0]["box"]
        if scale != 1.0:
            x = int(x / scale)
            y = int(y / scale)
            width = int(width / scale)
            height = int(height / scale)

        # Add 10% margin around the face
        pad_x = int(width * 0.1)
        pad_y = int(height * 0.1)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(orig_w, x + width + pad_x)
        y2 = min(orig_h, y + height + pad_y)

        face = img[y1:y2, x1:x2]

    if face is None or face.size == 0:
        face = img

    face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(face_rgb).resize((224, 224))
    face_array = np.asarray(image).astype("float64")
    expanded_img = np.expand_dims(face_array, axis=0)
    preprocessed_img = preprocess_input(expanded_img)

    # Direct tensor call for thread-safe, low-latency inference
    embedding = model(preprocessed_img, training=False)
    return np.asarray(embedding).flatten()


# ============================================================
# INSTANT VECTORIZED RECOMMENDATION
# ============================================================

def recommend(features, top_n=5):
    """Vectorized cosine similarity against pre-normalized celebrity embeddings."""
    feat = np.array(features, dtype=np.float32)
    feat_norm = np.linalg.norm(feat)
    if feat_norm > 0:
        feat = feat / feat_norm

    # Single BLAS matrix-vector product in 2 milliseconds
    similarity = np.dot(normalized_features, feat)
    sorted_indices = np.argsort(similarity)[::-1]

    seen_names = set()
    unique_indices = []
    unique_scores = []

    for idx in sorted_indices:
        stored_path = str(filenames[idx]).replace("\\", "/")
        matched_filename = os.path.basename(stored_path)
        name = os.path.splitext(matched_filename)[0]
        name = re.sub(r"[\._]?\d+$", "", name)
        normalized_name = name.replace("_", " ").strip().lower()

        if normalized_name not in seen_names:
            seen_names.add(normalized_name)
            unique_indices.append(idx)
            unique_scores.append(similarity[idx])

        if len(unique_indices) >= top_n:
            break

    return unique_indices, unique_scores


# ============================================================
# CELEBRITY IMAGE SERVING ROUTE
# ============================================================

@app.route("/celebrity-image/<path:filepath>", methods=["GET"])
def serve_celebrity_image(filepath):
    """Directly serve celebrity dataset images without slow file copies."""
    safe_path = filepath.replace("\\", "/").strip("/")
    
    # Try directly under DATA_DIR / Data / data
    for base in [DATA_DIR, os.path.join(PROJECT_DIR, "Data"), os.path.join(PROJECT_DIR, "data"), PROJECT_DIR]:
        full_path = os.path.normpath(os.path.join(base, safe_path))
        if os.path.isfile(full_path):
            return send_file(full_path, mimetype="image/jpeg", max_age=86400)
    
    # Fallback to static matches folder
    match_candidate = os.path.join(MATCH_FOLDER, os.path.basename(safe_path))
    if os.path.isfile(match_candidate):
        return send_file(match_candidate, mimetype="image/jpeg", max_age=86400)

    return jsonify({"error": "Image not found"}), 404


# ============================================================
# RECOGNIZE API
# ============================================================

@app.route("/recognize", methods=["POST", "OPTIONS"])
def recognize():
    # Respond to CORS preflight OPTIONS requests immediately
    if request.method == "OPTIONS":
        return "", 204

    if "image" not in request.files:
        return jsonify({"error": "No file uploaded. Please select an image."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    raw_filename = secure_filename(file.filename) or f"upload_{int(time.time())}.jpg"
    unique_filename = f"{int(time.time() * 1000)}_{raw_filename}"
    upload_path = os.path.join(UPLOAD_FOLDER, unique_filename)
    file.save(upload_path)

    try:
        t0 = time.time()
        features = extract_features(upload_path)
        indices, scores = recommend(features, top_n=5)
        print(f"Recognition processed in {time.time() - t0:.2f}s")

        match_results = []
        base_url = get_base_url()

        for idx, score in zip(indices, scores):
            stored_path = str(filenames[idx]).replace("\\", "/")
            matched_path = resolve_image_path(filenames[idx])
            matched_filename = os.path.basename(stored_path)

            # Copy to match folder if resolved on disk
            if matched_path and os.path.isfile(matched_path):
                dest_path = os.path.join(MATCH_FOLDER, matched_filename)
                if not os.path.exists(dest_path):
                    try:
                        shutil.copy2(matched_path, dest_path)
                    except Exception:
                        pass

            predicted_actor = os.path.splitext(matched_filename)[0]
            predicted_actor = re.sub(r"[\._]?\d+$", "", predicted_actor).replace("_", " ")

            # Build image URL using direct static or celebrity-image endpoint
            relative_subpath = stored_path.replace("data/", "").replace("Data/", "").lstrip("/")
            image_url = f"{base_url}/celebrity-image/{relative_subpath}"

            match_results.append({
                "image": image_url,
                "name": predicted_actor.strip(),
                "similarity": max(0.0, min(100.0, round(float(score) * 100, 2)))
            })

        return jsonify({
            "uploaded_image": f"{base_url}/static/uploads/{unique_filename}",
            "matches": match_results
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# ============================================================
# ROOT & HEALTH CHECK ENDPOINTS
# ============================================================

@app.route("/", methods=["GET", "OPTIONS"])
def root():
    if request.method == "OPTIONS":
        return "", 204
    return jsonify({
        "status": "online",
        "service": "AI Face Recognition Match API",
        "endpoints": {
            "health": "/health",
            "recognize": "POST /recognize",
            "celebrity_image": "GET /celebrity-image/<path>"
        }
    })


@app.route("/health", methods=["GET", "OPTIONS"])
def health():
    if request.method == "OPTIONS":
        return "", 204
    return jsonify({
        "status": "ok",
        "backend_url": get_base_url(),
        "total_embeddings": int(normalized_features.shape[0]),
        "total_filenames": len(filenames),
        "data_dir_exists": os.path.isdir(DATA_DIR)
    })


# ============================================================
# RUN SERVER
# ============================================================

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )