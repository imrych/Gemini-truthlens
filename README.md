# 🕵️‍♂️ TruthLens

**Detection Tool for AI-Generated Media Using EfficientNetB4 and Grad-CAM**

TruthLens is a web-based application designed to detect AI-generated images using advanced deep learning models. It integrates explainable AI (Grad-CAM) to visualize how decisions are made, and features a gamified AI literacy quiz to promote responsible media consumption.

---

## 🔍 Features

* 🧠 **AI Detection** using **EfficientNetB4** 
* 🔥 **Explainable AI** with **Grad-CAM** heatmaps for visual justification
* 🧪 **AI Literacy Quiz** — A little quiz on spoting a AI genrated image
* 📸 **Upload Images** and get real-time detection results
* 🗃️ **User History Tracking** (date, media type, model used, detection result)
* 🔐 **Secure Storage** of results Firebase
* 🌐 **Web Interface** built with HTML/CSS/JS and Python backend (Flask/FastAPI)
* ☁️ **Azure** for model training and **Firebase Hosting** for deployment

---

## 🧰 Tech Stack

| Layer          | Technology                    |
| -------------- | ----------------------------- |
| Frontend       | HTML, CSS, JavaScript         |
| Backend        | Python (Flask or FastAPI)     |
| ML Models      | EfficientNetB4, ViT, Grad-CAM |
| Storage        | Firabase Database & Storage   |
| Model Training | Azure ML, Azure Blob Storage  |
| Deployment     | Firebase Hosting              |

---

## 📁 Project Structure

```
truthlens/
│
├── backend/                # Python API for detection
│   ├── models/             # Trained models (EfficientNet, ViT)
│   ├── grad_cam.py         # Grad-CAM visualization logic
│   └── detection.py        # Detection controller
│
├── frontend/               # HTML/CSS/JS UI
│   ├── index.html
│   ├── quiz.html
│   └── result.html
│
├── static/                 # Media uploads and outputs
│
├── database/               # MySQL schema and connection
│   └── schema.sql
│
└── README.md
```

---

## 🧪 Usage

1. 🎮 **Complete the AI Literacy Quiz**
2. 📤 **Upload an image or video**
3. 🧠 **Detection runs using selected model**
4. 🔥 **View result with Grad-CAM heatmap**
5. 🗂️ **History saved to database**

---

## 💾 Database Overview

* `users_info` – stores user data
* `quiz_scores` – stores scores and attempts
* `detection_history` – stores media type, model used, result, and date

---

## ⚙️ Setup Instructions

```bash
# 1. Clone repo
git clone https://github.com/your-username/truthlens.git
cd truthlens

# 2. Install backend dependencies
cd backend
pip install -r requirements.txt

# 3. Run backend server
python app.py

# 4. Open frontend in browser
```

---

## �️ Deepfake Detection (NEW!)

TruthLens now includes a **machine learning-powered deepfake detection** system that can analyze both images and videos!

### Features:
- 🖼️ **Image Detection** - Upload any image to detect if it's real or AI-generated
- 🎬 **Video Detection** - Analyze videos frame-by-frame for deepfake content
- 📊 **Confidence Scores** - Get detailed probability breakdowns
- 🎨 **Modern UI** - Beautiful, responsive interface with drag-and-drop upload
- ⚡ **Real-time Results** - Fast analysis with immediate feedback

### Quick Start:

1. **Install Dependencies:**
   ```powershell
   cd backend
   pip install -r requirements.txt
   ```

2. **Start Backend Server:**
   ```powershell
   # From project root
   .\start_backend.ps1
   
   # OR manually
   cd backend
   python app.py
   ```

3. **Open Detection Page:**
   Navigate to `User/Detection.html` in your browser

### API Endpoints:
- `GET /api/health` - Check server status
- `POST /api/detect` - Detect deepfake in single file
- `POST /api/detect/batch` - Analyze multiple files

### Model Details:
- **Architecture:** ResNet-50
- **Task:** Binary Classification (Real vs Fake)
- **Framework:** PyTorch
- **Input:** 224x224 RGB images
- **Supports:** JPG, PNG, GIF, BMP, MP4, AVI, MOV, MKV, WEBM

For detailed setup instructions, see [SETUP_GUIDE.md](SETUP_GUIDE.md)

---

## �📌 Notes

* Models trained weekly on Azure ML
* Results stored in MySQL & media in GCS
* Minimum quiz score is required to unlock detection

---

## 👨‍💻 Authors

* Kimberly Joy Lonzaga
* Erych Qwin C. Rubio
* Carl T. Lachica
  * Capstone Project – College of Information Systems and Technology Management, PLM

