import os
import sys
import types
import gdown
import pickle
import numpy as np

# Apply Keras 2 / TF shims before importing VGGFace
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


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EMBEDDING_PKL = os.path.join(BASE_DIR, "embedding.pkl")
FILENAMES_PKL = os.path.join(BASE_DIR, "filenames.pkl")
NORMALIZED_NPY = os.path.join(BASE_DIR, "normalized_embeddings.npy")


def download_file(file_id, dest_path):
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 1000:
        print(f"File already exists: {os.path.basename(dest_path)} ({os.path.getsize(dest_path)} bytes)")
        return
    print(f"Downloading {os.path.basename(dest_path)} from Google Drive...")
    url = f"https://drive.google.com/uc?id={file_id}"
    try:
        gdown.download(id=file_id, output=dest_path, quiet=False)
    except Exception:
        gdown.download(url=url, output=dest_path, quiet=False)


def prepare_data():
    print("=== [1/3] Downloading Dataset Files ===")
    download_file("1YAR1DOUCF7BTkhrrDjRbWRVgDXJdg5AB", EMBEDDING_PKL)
    download_file("1SyTGMYqfWm5eKKIoLBO9kfDNCUh__U4v", FILENAMES_PKL)

    print("=== [2/3] Building Fast Memory-Mapped Matrix ===")
    if not os.path.exists(NORMALIZED_NPY) or os.path.getsize(NORMALIZED_NPY) < 1000:
        print("Converting embedding.pkl to pre-normalized memory-mapped float32 matrix...")
        with open(EMBEDDING_PKL, "rb") as f:
            raw_features = pickle.load(f)
        matrix = np.array(raw_features, dtype=np.float32)
        del raw_features

        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        matrix /= norms
        np.save(NORMALIZED_NPY, matrix)
        del matrix
        print("Created normalized_embeddings.npy successfully!")
    else:
        print("normalized_embeddings.npy already built.")

    print("=== [3/3] Pre-downloading VGGFace ResNet50 Weights ===")
    try:
        from keras_vggface.vggface import VGGFace
        _ = VGGFace(
            model="resnet50",
            include_top=False,
            input_shape=(224, 224, 3),
            pooling="avg"
        )
        print("VGGFace ResNet50 weights cached successfully.")
    except Exception as e:
        print(f"Note: VGGFace model download warning during build: {e}")

    print("=== Build-time data preparation complete! ===")


if __name__ == "__main__":
    prepare_data()
