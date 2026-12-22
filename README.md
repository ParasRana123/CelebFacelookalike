# AI-Powered Celebrity Lookalike & Facial Recognition System

A full-stack deep learning web application that detects faces from user-uploaded portraits and retrieves the **Top-5 most visually similar celebrity lookalikes** from an indexed gallery of **14,713 images across 126 celebrities**. Built with **VGGFace (ResNet50)**, **MTCNN**, vectorized **Cosine Similarity**, **Flask**, and **React 19**.

- **Live Website**: [https://celeb-face-sable.vercel.app/](https://celeb-face-sable.vercel.app/)
- **Demo Video**: [https://res.cloudinary.com/d3ukbssg/video/upload/v1787560254/celeb_match_record.mp4](https://res.cloudinary.com/d3ukbssg/video/upload/v1787560254/celeb_match_record.mp4)

---

## Key Features

- **Resilient Multi-Stage Face Detection**: Uses **MTCNN** with automatic high-resolution downscaling (max 1,024 px) and 10% bounding-box padding for clean facial crops, backed by an OpenCV **Haar Cascade** fallback and a center-crop fallback if no face is detected.
- **Deep Facial Feature Extraction**: Generates **2,048-dimensional** L2-normalized facial embeddings using a pretrained **VGGFace (ResNet50)** backbone (`23.56M` parameters, global average pooling) via thread-safe direct tensor inference (`model(x, training=False)`).
- **Top-5 Unique Celebrity Retrieval**: Computes real-time similarity across all **14,713** embeddings with a single vectorized BLAS matrix-vector product (`np.dot`), deduplicating repeated photos of the same celebrity so results always return **5 distinct lookalikes** with percentage match scores.
- **Ultra-Low-RAM Memory-Mapped Serving**: Stores pre-normalized embeddings as a `float32` NumPy matrix (`normalized_embeddings.npy`, `mmap_mode="r"`), achieving **0.03 MB** traced Python RAM overhead vs **121.87 MB** when loading `embedding.pkl` — optimized for 512 MB free-tier cloud containers.
- **Modern Interactive React UI**: Dark gold-themed single-page interface featuring drag-and-drop or file-picker image uploads (PNG, JPG, JPEG, WEBP; up to 32 MB), live image preview with change/remove actions, ranked match cards (Gold/Silver/Bronze badges), animated similarity bars, and fallback avatars.
- **Production-Ready API & Cold-Start Handling**: Flask + Gunicorn REST API with global CORS, `/health` and `/celebrity-image/<path>` routes, automatic Google Drive data bootstrapping (`download_data.py` via `gdown`), a 120 s frontend timeout, and dynamic cold-start status tips during free-tier wake-ups.
- **Reproducible Evaluation Suite**: Standalone script (`backend/evaluate.py`) that benchmarks identification, retrieval, verification, 5-fold nearest-centroid classification, memory usage, and latency, exporting results to `backend/evaluation_results.json`.

---

## Architecture

```mermaid
flowchart LR
    U["User Photo (React + Vite UI)"] -->|"POST /recognize"| API["Flask + Gunicorn API"]
    API --> D["Downscale (<=1024 px) & MTCNN Face Detect"]
    D -.->|"Fallback"| H["Haar Cascade / Center Crop"]
    D --> V["VGGFace ResNet50 (2048-D Embedding)"]
    H --> V
    V --> S["L2-Normalized Vectorized Cosine Search (np.dot)"]
    M["Memory-Mapped Index (14,713 x 2,048 float32)"] --> S
    S --> R["Top-5 Unique Celebrity Matches + Similarity %"]
    R --> U
```

---

## Evaluation Metrics & Benchmarks

All metrics below were measured directly on the project's indexed embedding matrix (`14,713` images, `126` identities) using [`backend/evaluate.py`](backend/evaluate.py) (full raw output saved in [`backend/evaluation_results.json`](backend/evaluation_results.json)).

### Dataset & Index Profile

| Metric | Value |
| :--- | :--- |
| Indexed Images | **14,713** |
| Unique Celebrity Identities | **126** |
| Images per Identity | Min: 43 · Max: 661 · Mean: 116.77 · Median: 93.5 |
| Model Backbone | VGGFace ResNet50 (`23,561,152` params) |
| Embedding Vector | `2,048`-D, `float32`, L2-normalized (`0` NaN / `0` Inf) |
| Matrix File Size | `114.95 MB` (`normalized_embeddings.npy`) vs `115.76 MB` (`embedding.pkl`) |

### Identification & Retrieval (Leave-One-Out, All 14,713 Queries)

Each image is queried against the remaining `14,712` images (self-similarity masked to `-∞`). **Duplicate-Filtered** additionally excludes any gallery item with cosine similarity `≥ 0.9999` (`1,041` near-duplicate pairs affecting `1,358` queries).

| Metric | Standard LOO | Duplicate-Filtered LOO |
| :--- | :---: | :---: |
| **Rank-1 (Top-1) Accuracy (Micro)** | **85.06%** | 82.02% |
| **Rank-1 (Top-1) Accuracy (Macro)** | **90.14%** | 89.19% |
| **Rank-3 Accuracy (Unique Identity)** | 90.18% | 88.25% |
| **Rank-5 Accuracy (Unique Identity)** | **93.08%** | 91.73% |
| **Rank-5 Accuracy (Macro, Unique Identity)** | **94.97%** | 94.52% |
| **Rank-10 Accuracy (Unique Identity)** | 96.35% | 95.81% |
| **MRR (Unique Identity, Micro)** | **0.8864** | 0.8636 |
| **MRR (Unique Identity, Macro)** | **0.9236** | 0.9163 |
| **mAP (Exact, Micro / Macro)** | 0.5611 / **0.6945** | 0.5607 / 0.6944 |

*(Image-level Rank-3 / Rank-5 / Rank-10 accuracy: **89.05% / 91.02% / 93.85%** standard; **86.82% / 89.20% / 92.71%** duplicate-filtered. Image-level MRR: **0.8785** standard / **0.8541** duplicate-filtered.)*

### Face Verification (50,000 Genuine + 50,000 Impostor Pairs, Seed = 42)

| Metric | Value |
| :--- | :---: |
| **ROC-AUC** | **0.9217** |
| **Best Verification Accuracy** (threshold = `0.4298`) | **88.21%** |
| **Equal Error Rate (EER)** (threshold = `0.3695`) | **13.24%** |
| **Precision / Recall / F1 @ EER** | **0.8676** |
| **TAR @ FAR = 5%** | **80.98%** |
| **TAR @ FAR = 1%** | 58.69% |
| **TAR @ FAR = 0.1%** | 8.23% |
| **Genuine Cosine Similarity** (same celebrity) | `0.5763 ± 0.1757` |
| **Impostor Cosine Similarity** (different celebrity) | `0.2320 ± 0.1257` |
| **Separability ($d'$)** | **2.254** |

### 5-Fold Stratified Nearest-Centroid Classification

| Metric | Mean ± Std |
| :--- | :---: |
| **Top-1 Accuracy** | **74.55% ± 0.53%** |
| **Top-5 Accuracy** | **87.96% ± 0.41%** |
| **Macro Precision** | **0.8613 ± 0.0051** |
| **Macro Recall** | **0.8698 ± 0.0038** |
| **Macro F1-Score** | **0.8540 ± 0.0047** |
| **Weighted F1-Score** | 0.7573 ± 0.0057 |

> **Per-Class Diagnostic Note**: **100 / 126 celebrity classes** achieve `≥ 90%` centroid accuracy (**97.91% median class centroid accuracy**). Macro metrics (`90.14%` Rank-1, `0.8540` F1) exceed micro/weighted metrics because several large web-scraped folders (e.g., 369–661 images) contain noisier, unfiltered images.

### System Performance & Optimization Benchmarks (CPU)

| Benchmark | Optimized (`main.py`) | Baseline | Speedup / Savings |
| :--- | :---: | :---: | :---: |
| **Index Load Time** | **2.30 ms** (`mmap` reopen; 3.72 ms initial) | 487.40 ms (`pickle.load`) | **211.5× faster** |
| **Index Peak Python RAM** | **0.03 MB** (`mmap_mode="r"`) | 121.87 MB (`pickle.load`) | **>99.9% lower RAM** |
| **Cosine Search Latency** (mean / p95 / p99) | **6.80 ms** / 7.45 ms / 7.75 ms (`5.14 ms` dot-product) | 5,745.12 ms (naive `sklearn` loop) | **844.9× faster** |
| **Search Throughput** | **147.1 QPS** | 0.17 QPS | **844.9× higher** |

**Live End-to-End CPU Inference** (29 readable randomly sampled dataset images with MTCNN + VGGFace ResNet50 + vectorized search):

| Stage | Metric |
| :--- | :---: |
| **MTCNN Face Detection Rate** | **100.0%** (29/29) |
| **MTCNN Detection Latency (mean)** | `167.6 ms` |
| **VGGFace Inference + Search (mean)** | `357.0 ms` |
| **End-to-End Latency (mean / p50 / p95)** | **`531.5 ms` / `461.3 ms` / `970.3 ms`** |

> **Evaluation Methodology Notes**:
> - Ground-truth identity labels are taken from the 126 celebrity directory names inside `filenames.pkl`.
> - The precomputed gallery embeddings (`embedding.pkl`) were generated by resizing images directly to `224 × 224` (see `juptyter_files/feature_extractor .ipynb`), whereas live user uploads run through MTCNN face cropping with Haar Cascade and center-crop fallbacks.
> - Latency benchmarks were run locally on CPU; production response times on Render's free tier (0.1 CPU, 512 MB RAM) will be higher, especially during cold starts.

---

## Tech Stack

- **Frontend**: React 19, Vite 8, Modern CSS, Axios
- **Backend**: Flask, Flask-CORS, Gunicorn
- **Deep Learning & Computer Vision**: TensorFlow 2.10, Keras 2.10, Keras-VGGFace (ResNet50), MTCNN, OpenCV, Pillow
- **Numerical & Evaluation**: NumPy, Scikit-Learn, SciPy
- **Deployment**: Vercel (Frontend), Render (Backend)

---

## Project Structure

```bash
├── backend/
│   ├── main.py                  # Flask REST API & face recognition pipeline
│   ├── evaluate.py              # Reproducible evaluation & latency benchmark suite
│   ├── evaluation_results.json  # Saved JSON report of all tested metrics
│   ├── download_data.py         # Embedding / model downloader & mmap builder
│   ├── requirements.txt         # Backend Python dependencies
│   ├── Procfile                 # Gunicorn process command for Render
│   └── static/                  # Temporary upload & match image storage
├── frontend/
│   ├── src/App.jsx              # React UI (upload, preview, results grid)
│   ├── public/                  # Static web assets
│   ├── package.json             # Frontend dependencies & scripts
│   ├── vite.config.js           # Vite build configuration
│   └── vercel.json              # Vercel SPA routing configuration
├── Data/                        # Dataset with 126 celebrity folders (~14.7K images)
├── juptyter_files/              # Feature extraction notebooks
│   ├── feature_extractor1.ipynb # Generates filenames.pkl
│   └── feature_extractor .ipynb # Generates embedding.pkl
├── DEPLOYMENT_GUIDE.md          # Step-by-step deployment guide (Vercel & Render)
├── render.yaml                  # Render service blueprint
├── runtime.txt                  # Python runtime specification (3.10.11)
└── README.md
```

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Service status and available endpoints |
| `GET` | `/health` | Health check returning embedding count, filename count, and dataset status |
| `POST` | `/recognize` | Accepts `multipart/form-data` with field `image`; returns Top-5 unique celebrity matches with similarity scores |
| `GET` | `/celebrity-image/<path>` | Serves matched celebrity images directly from the dataset directory |

---

## Installation

> **Note**: Python `3.8–3.10` (e.g., `3.10.11`) is recommended for TensorFlow 2.10 / Keras-VGGFace, and Node.js `18+` for the React frontend.

1. **Clone the Repository**

   ```bash
   git clone https://github.com/ParasRana123/CelebFacelookalike.git
   cd CelebFacelookalike
   ```

2. **Set up the Backend**

   ```bash
   cd backend
   python -m venv venv

   # Windows:
   venv\Scripts\activate
   # macOS/Linux:
   source venv/bin/activate

   pip install -r requirements.txt
   ```

3. **Start the Flask Backend API**

   ```bash
   python main.py
   ```
   *Runs at `http://127.0.0.1:5000` (automatically downloads/builds `embedding.pkl`, `filenames.pkl`, and `normalized_embeddings.npy` if missing).*

4. **Set up and Start the Frontend**

   In a separate terminal:

   ```bash
   cd frontend
   npm install
   npm run dev
   ```
   *Runs at `http://localhost:5173`.*

5. **Reproduce Evaluation Metrics**

   ```bash
   cd backend
   python evaluate.py
   # Include live MTCNN + VGGFace ResNet50 CPU latency benchmark:
   python evaluate.py --with-model --num-live-samples 30
   ```

6. **(Optional) Re-extract Embeddings for a Custom Dataset**

   ```bash
   cd juptyter_files
   pip install notebook
   jupyter notebook
   ```

---

## Contributing

Contributions are welcome! Feel free to open an issue or submit a pull request for bug fixes, dataset curation improvements, or new features.

## License

This project is licensed under the MIT License — see the LICENSE file for details.
