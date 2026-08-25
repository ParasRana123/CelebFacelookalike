# AI-Powered Facial Recognition Match System

A web application that detects faces from user-uploaded images and matches them with celebrity faces using deep learning techniques. Powered by the **VGGFace (ResNet50)** model and **MTCNN** for robust face detection and recognition.

- **Live Website**: [https://celeb-face-sable.vercel.app/](https://celeb-face-sable.vercel.app/)
- **Demo Video**: [https://res.cloudinary.com/d3ukbssg/video/upload/v1787560254/celeb_match_record.mp4](https://res.cloudinary.com/d3ukbssg/video/upload/v1787560254/celeb_match_record.mp4)

## Features

- Upload any face image and get matched with celebrity lookalikes
- Accurate face detection and alignment using `MTCNN`
- Deep facial feature extraction using `ResNet50-based VGGFace` model
- Real-time similarity scoring with `Cosine Similarity`
- Smooth, responsive React user interface for an interactive experience

## Tech Stack

- **Frontend**: React 19, Vite, Modern CSS, Axios
- **Backend**: Flask, Flask-CORS, Gunicorn
- **Deep Learning & Computer Vision**: TensorFlow, Keras, Keras-VGGFace (ResNet50), MTCNN, OpenCV, Pillow
- **Similarity Metric**: Cosine Similarity (Scikit-Learn, NumPy)
- **Deployment**: Vercel (Frontend), Render (Backend)

## Project Structure

```bash
├── backend/
│   ├── main.py                  # Flask REST API & face recognition pipeline
│   ├── download_data.py         # Embedding / dataset downloader utility
│   ├── requirements.txt         # Backend Python dependencies
│   ├── Procfile                 # Deployment process command for Render
│   └── static/                  # Temporary upload & match image storage
├── frontend/
│   ├── src/                     # React application source code
│   ├── public/                  # Static web assets
│   ├── package.json             # Frontend dependencies & scripts
│   ├── vite.config.js           # Vite build configuration
│   └── vercel.json              # Vercel SPA routing configuration
├── Data/                        # Dataset with 126+ celebrity folders
├── juptyter_files/              # Jupyter notebooks for feature extraction
│   ├── feature_extractor1.ipynb # Generates filenames.pkl
│   └── feature_extractor .ipynb # Generates embedding.pkl
├── DEPLOYMENT_GUIDE.md          # Step-by-step deployment guide (Vercel & Render)
├── render.yaml                  # Render service blueprint
├── runtime.txt                  # Python runtime specification (3.10.11)
└── README.md
```

## Installation

> **Note**: Python 3.8 – 3.10 (e.g. Python 3.10.11) is recommended for TensorFlow 2.10 / Keras-VGGFace, and Node.js 18+ for the React frontend.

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

   # Install dependencies
   pip install -r requirements.txt
   ```

3. **Start the Flask Backend API**

   ```bash
   python main.py
   ```
   *The backend will run at `http://127.0.0.1:5000` (automatically loads or downloads `embedding.pkl` & `filenames.pkl`).*

4. **Set up and Start the Frontend**

   In a separate terminal window:

   ```bash
   cd frontend
   npm install
   npm run dev
   ```
   *The frontend will run at `http://localhost:5173`.*

5. **(Optional) Run Jupyter Notebooks for Custom Feature Extraction**

   To re-extract embeddings from your own dataset:

   ```bash
   cd juptyter_files
   pip install notebook
   jupyter notebook
   ```

## Contributing

We welcome contributions from the community! Whether you're interested in improving features, fixing bugs, or adding new functionality, your input is valuable. Feel free to reach out to us with your ideas and suggestions.

## License

This project is licensed under the MIT License - see the LICENSE file for details.