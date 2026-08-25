# 🚀 Complete Deployment Guide: Vercel (Frontend) & Render (Backend)

This comprehensive guide walks you through deploying your **AI Facial Recognition Match System** completely **for free** using:
- **Render** for the Python / Flask Deep Learning Backend API
- **Vercel** for the React / Vite Frontend

---

## 📑 Table of Contents
1. [Architecture Overview](#-architecture-overview)
2. [Prerequisites](#-prerequisites)
3. [Step 1: Push Project to GitHub](#step-1-push-project-to-github)
4. [Step 2: Deploy Backend on Render (Free)](#step-2-deploy-backend-on-render-free)
5. [Step 3: Deploy Frontend on Vercel (Free)](#step-3-deploy-frontend-on-vercel-free)
6. [Step 4: Test & Verify](#step-4-test--verify)
7. [💡 Free Tier Tips & Keeping Render Awake](#-free-tier-tips--keeping-render-awake)
8. [🛠️ Troubleshooting](#-troubleshooting)

---

## 🏛️ Architecture Overview

```
 ┌──────────────────────┐         HTTP POST /recognize        ┌─────────────────────────┐
 │   Vercel (Frontend)  │ ─────────────────────────────────>  │     Render (Backend)    │
 │   React + Vite SPA   │ <─────────────────────────────────  │   Flask + VGGFace + MTCNN│
 └──────────────────────┘         JSON Matches & Image URLs    └─────────────────────────┘
```

- **Frontend (Vercel)**: Fast global CDN hosting of the single-page application.
- **Backend (Render)**: Runs the Flask API with Gunicorn, automatically downloads embeddings from Google Drive on first boot, and executes face detection & similarity comparison.

---

## 🧰 Prerequisites

1. A [GitHub](https://github.com/) account.
2. A [Render](https://render.com/) account (free sign-up with GitHub).
3. A [Vercel](https://vercel.com/) account (free sign-up with GitHub).

---

## Step 1: Push Project to GitHub

Ensure all recent changes are committed and pushed to your GitHub repository:

```bash
git add .
git commit -m "Configure deployment files for Render and Vercel"
git push origin main
```

*(Note: `embedding.pkl` is automatically downloaded on Render from Google Drive during startup via `gdown`, so you don't need to push large pickle files).*

---

## Step 2: Deploy Backend on Render (Free)

### Method A: Manual Setup (Recommended & Simplest)

1. Log in to [Render Dashboard](https://dashboard.render.com/).
2. Click **"New +"** in the top right and select **"Web Service"**.
3. Choose **"Build and deploy from a Git repository"** and select your `CelebFacelookalike` repository.
4. Fill in the service configuration details:

| Setting | Value | Explanation |
| :--- | :--- | :--- |
| **Name** | `face-recognition-backend` | Name for your service |
| **Region** | `Oregon (US West)` or closest | Free tier region |
| **Branch** | `main` | Production branch |
| **Root Directory** | *(Leave blank)* | Uses root of repo so `Data/` folder is accessible |
| **Runtime** | `Python 3` | Standard Python runtime |
| **Build Command** | `pip install --upgrade pip && pip install -r backend/requirements.txt` | Installs backend dependencies |
| **Start Command** | `gunicorn --chdir backend --workers 1 --threads 4 --timeout 180 --bind 0.0.0.0:$PORT main:app` | Starts Gunicorn with safe memory limits |
| **Instance Type** | `Free` (0.1 CPU, 512 MB RAM) | Free tier |

5. Scroll down to **Environment Variables** and add:
   - Key: `PYTHON_VERSION`
   - Value: `3.10.11`

6. Click **"Create Web Service"**.

7. **Monitor the Build**:
   - Render will clone your repository, install the dependencies, start Gunicorn, and download the `embedding.pkl` (121MB) and `filenames.pkl` files.
   - Once complete, you will see a status badge: `Live` 🟢.
   - Copy your Render backend URL (e.g., `https://face-recognition-backend.onrender.com`).

8. **Test the Backend**:
   - Open `https://your-backend-name.onrender.com/` in your browser.
   - You should see:
     ```json
     {
       "status": "online",
       "service": "AI Face Recognition Match API"
     }
     ```

---

## Step 3: Deploy Frontend on Vercel (Free)

1. Log in to [Vercel Dashboard](https://vercel.com/dashboard).
2. Click **"Add New..."** -> **"Project"**.
3. Import your `CelebFacelookalike` repository from GitHub.
4. In the **Configure Project** screen:
   - **Project Name**: `face-recognition-frontend` (or your choice)
   - **Framework Preset**: `Vite` (automatically detected)
   - **Root Directory**: Click **Edit** and select `frontend` folder (Click **Continue**).
5. Expand **Environment Variables** and add:
   - **Name**: `VITE_API_URL`
   - **Value**: Your Render Backend URL from Step 2 (e.g., `https://face-recognition-backend.onrender.com`)
   *(Make sure there is no trailing slash `/`)*
6. Click **"Deploy"**.
7. Vercel will build the React Vite bundle in ~30 seconds and provide your live URL (e.g., `https://face-recognition-frontend.vercel.app`).

---

## Step 4: Test & Verify

1. Open your live Vercel URL in your browser.
2. Upload a clear portrait photo.
3. Click **"Find My Celebrity Match"**.
4. The system will detect the face, compute embeddings with ResNet50, calculate cosine similarity against 14,000+ celebrity images, and display the top 5 matches with similarity percentages.

---

## 💡 Free Tier Tips & Keeping Render Awake

### Understanding Render Free Tier "Cold Starts"
- Render Free Tier puts web services to sleep after **15 minutes of inactivity**.
- When asleep, the first new request takes **~30–50 seconds** to spin up and load the ML model into memory. Subsequent requests are fast and instant.

### How to keep Render Backend Awake for 100% Instant Responses (Free)
You can use a free uptime monitor to ping your backend's `/health` endpoint every 10–14 minutes:
1. Go to [Cron-job.org](https://cron-job.org/) or [UptimeRobot](https://uptimerobot.com/) (both 100% free).
2. Create a new HTTP monitor:
   - **URL**: `https://your-backend-name.onrender.com/health`
   - **Interval**: Every `10 minutes`
3. This keeps the free instance warm so your users never experience a cold start delay.

---

## 🛠️ Troubleshooting

### 1. "Request failed with status code 500" / "No face detected"
- **Reason**: The uploaded image might not contain a detectable front-facing face or the image resolution/contrast is too low.
- **Fix**: Upload a well-lit, frontal portrait photo without heavy occlusion (sunglasses, masks).

### 2. CORS Errors in Browser Console
- **Fix**: The backend already has `CORS(app)` enabled. Ensure your `VITE_API_URL` in Vercel environment variables points to the exact `https://...` Render URL without trailing spaces.

### 3. Vercel 404 on Refresh
- **Fix**: The included `frontend/vercel.json` contains rewrite rules (`"source": "/(.*)", "destination": "/index.html"`) preventing 404 errors on single-page routing.

### 4. Render Out of Memory (OOM)
- **Fix**: The Gunicorn start command is specifically tuned with `--workers 1 --threads 4` and `--timeout 180` to stay strictly within Render's 512MB RAM free limit.
