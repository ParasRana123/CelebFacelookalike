import os
import sys
import types

# ============================================================
# KERAS 2.x / TENSORFLOW COMPATIBILITY SHIM FOR KERAS-VGGFACE
# ============================================================
# keras-vggface was developed for older Keras and imports
# `keras.engine.topology` and internal utilities that were reorganized in TF2.
# We register compatibility shims in sys.modules prior to importing keras_vggface.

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


from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
import cv2
from mtcnn import MTCNN
import numpy as np
from keras_vggface.utils import preprocess_input
from keras_vggface.vggface import VGGFace
import pickle
from sklearn.metrics.pairwise import cosine_similarity
from werkzeug.utils import secure_filename
import shutil
import re
import gdown


# ============================================================
# PATH CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
DATA_DIR = os.path.join(PROJECT_DIR, "data")

EMBEDDING_PATH = os.path.join(BASE_DIR, "embedding.pkl")
FILENAMES_PATH = os.path.join(BASE_DIR, "filenames.pkl")

STATIC_DIR = os.path.join(BASE_DIR, "static")
UPLOAD_FOLDER = os.path.join(STATIC_DIR, "uploads")
MATCH_FOLDER = os.path.join(STATIC_DIR, "matches")
BACKEND_URL = os.environ.get("BACKEND_URL", "").rstrip("/")


def get_base_url():
    """Resolve backend base URL dynamically from request or environment variable."""
    if BACKEND_URL:
        return BACKEND_URL
    try:
        return request.host_url.rstrip("/")
    except Exception:
        return "http://127.0.0.1:5000"


# ============================================================
# DOWNLOAD REQUIRED FILES
# ============================================================

if not os.path.exists(EMBEDDING_PATH):
    gdown.download(
        "https://drive.google.com/uc?id=1YAR1DOUCF7BTkhrrDjRbWRVgDXJdg5AB",
        EMBEDDING_PATH,
        quiet=False
    )

if not os.path.exists(FILENAMES_PATH):
    gdown.download(
        "https://drive.google.com/uc?id=1SyTGMYqfWm5eKKIoLBO9kfDNCUh__U4v",
        FILENAMES_PATH,
        quiet=False
    )


# ============================================================
# FLASK CONFIGURATION
# ============================================================

app = Flask(
    __name__,
    static_folder=STATIC_DIR,
    static_url_path="/static"
)

CORS(app)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MATCH_FOLDER"] = MATCH_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(MATCH_FOLDER, exist_ok=True)


# ============================================================
# LOAD MODELS AND DATA
# ============================================================

detector = MTCNN()

model = VGGFace(
    model="resnet50",
    include_top=False,
    input_shape=(224, 224, 3),
    pooling="avg"
)

with open(EMBEDDING_PATH, "rb") as f:
    feature_list = pickle.load(f)

with open(FILENAMES_PATH, "rb") as f:
    filenames = pickle.load(f)


# ============================================================
# RESOLVE IMAGE PATH
# ============================================================

def resolve_image_path(image_path):
    if not image_path:
        raise ValueError("Empty image path received.")

    image_path_str = str(image_path).replace("\\", "/")

    if os.path.isabs(image_path_str) and os.path.isfile(image_path_str):
        return os.path.normpath(image_path_str)

    # Try direct join with PROJECT_DIR
    direct_path = os.path.normpath(os.path.join(PROJECT_DIR, image_path_str))
    if os.path.isfile(direct_path):
        return direct_path

    # Handle case mismatch between "Data" and "data" folder names on Linux
    parts = image_path_str.split("/")
    if len(parts) >= 2:
        alt_data_upper = os.path.normpath(os.path.join(PROJECT_DIR, "Data", *parts[1:]))
        if os.path.isfile(alt_data_upper):
            return alt_data_upper
        alt_data_lower = os.path.normpath(os.path.join(PROJECT_DIR, "data", *parts[1:]))
        if os.path.isfile(alt_data_lower):
            return alt_data_lower

    return direct_path


# ============================================================
# EXTRACT FACE FEATURES
# ============================================================

def extract_features(img_path):
    img = cv2.imread(img_path)

    if img is None:
        raise ValueError(
            f"Unable to read image: {img_path}"
        )

    results = detector.detect_faces(img)

    if not results:
        raise ValueError(
            "No face detected in the uploaded image."
        )

    x, y, width, height = results[0]["box"]

    x = max(0, x)
    y = max(0, y)

    face = img[
        y:y + height,
        x:x + width
    ]

    if face.size == 0:
        raise ValueError(
            "Unable to crop detected face."
        )

    face = cv2.cvtColor(
        face,
        cv2.COLOR_BGR2RGB
    )

    image = Image.fromarray(face).resize(
        (224, 224)
    )

    face_array = np.asarray(
        image
    ).astype("float64")

    expanded_img = np.expand_dims(
        face_array,
        axis=0
    )

    preprocessed_img = preprocess_input(
        expanded_img
    )

    return model.predict(
        preprocessed_img,
        verbose=0
    ).flatten()


# ============================================================
# FIND TOP MATCHES
# ============================================================

def recommend(features, top_n=5):
    similarity = [
        cosine_similarity(
            features.reshape(1, -1),
            f.reshape(1, -1)
        )[0][0]
        for f in feature_list
    ]

    sorted_indices = np.argsort(
        similarity
    )[::-1]

    seen_names = set()
    unique_indices = []
    unique_scores = []

    for idx in sorted_indices:
        stored_path = str(
            filenames[idx]
        ).replace("\\", "/")

        matched_filename = os.path.basename(
            stored_path
        )

        name = os.path.splitext(
            matched_filename
        )[0]

        name = re.sub(
            r"[\._]?\d+$",
            "",
            name
        )

        normalized_name = (
            name
            .replace("_", " ")
            .strip()
            .lower()
        )

        if normalized_name not in seen_names:
            seen_names.add(normalized_name)
            unique_indices.append(idx)
            unique_scores.append(similarity[idx])

        if len(unique_indices) >= top_n:
            break

    return unique_indices, unique_scores


# ============================================================
# RECOGNIZE API
# ============================================================

@app.route("/recognize", methods=["POST"])
def recognize():

    if "image" not in request.files:
        return jsonify({
            "error": "No file uploaded"
        }), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({
            "error": "No file selected"
        }), 400

    filename = secure_filename(
        file.filename
    )

    upload_path = os.path.join(
        UPLOAD_FOLDER,
        filename
    )

    file.save(upload_path)

    try:
        features = extract_features(
            upload_path
        )

        indices, scores = recommend(
            features,
            top_n=5
        )

        match_results = []

        for idx, score in zip(
            indices,
            scores
        ):
            matched_path = resolve_image_path(
                filenames[idx]
            )

            if not os.path.isfile(
                matched_path
            ):
                continue

            matched_filename = os.path.basename(
                matched_path
            )

            match_dest_path = os.path.join(
                MATCH_FOLDER,
                matched_filename
            )

            shutil.copy2(
                matched_path,
                match_dest_path
            )

            predicted_actor = os.path.splitext(
                matched_filename
            )[0]

            predicted_actor = re.sub(
                r"[\._]?\d+$",
                "",
                predicted_actor
            )

            predicted_actor = predicted_actor.replace(
                "_",
                " "
            )

            base_url = get_base_url()

            match_results.append({
                "image": (
                    f"{base_url}"
                    f"/static/matches/"
                    f"{matched_filename}"
                ),
                "name": predicted_actor,
                "similarity": round(
                    float(score) * 100,
                    2
                )
            })

        base_url = get_base_url()
        return jsonify({
            "uploaded_image": (
                f"{base_url}"
                f"/static/uploads/"
                f"{filename}"
            ),
            "matches": match_results
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500


# ============================================================
# ROOT & HEALTH CHECK ENDPOINTS
# ============================================================

@app.route("/", methods=["GET"])
def root():
    return jsonify({
        "status": "online",
        "service": "AI Face Recognition Match API",
        "endpoints": {
            "health": "/health",
            "recognize": "POST /recognize"
        }
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "backend_url": get_base_url(),
        "base_dir": BASE_DIR,
        "project_dir": PROJECT_DIR,
        "data_dir": DATA_DIR,
        "upload_folder": UPLOAD_FOLDER,
        "match_folder": MATCH_FOLDER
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