# Deepfake Detection Integration

This README explains how the machine learning model has been integrated into the Detection.html page.

## Overview

The deepfake detection system consists of:
1. **Frontend**: Detection.html - User interface for uploading files
2. **Backend API**: app.py - Flask server with REST endpoints
3. **ML Model**: inference.py - PyTorch model for detection
4. **Model File**: best_model.pth - Trained ResNet-50 model weights

## Architecture

### Backend Components

#### 1. inference.py
- **DeepfakeDetector Class**: Loads and runs the ML model
- **predict_image()**: Analyzes a single image
- **predict_video()**: Analyzes multiple frames from a video
- Uses ResNet-50 architecture with binary classification (Real/Fake)
- Returns confidence scores and probabilities

#### 2. app.py
- **Flask REST API** with CORS enabled
- **Endpoints**:
  - `GET /api/health` - Check if server and model are loaded
  - `POST /api/detect` - Detect deepfake in single file
  - `POST /api/detect/batch` - Detect deepfake in multiple files
- Handles file uploads, temporary storage, and cleanup
- Supports images (JPG, PNG, GIF, BMP) and videos (MP4, AVI, MOV, MKV, WEBM)

### Frontend Integration

#### Detection.html
- **Upload Interface**: Drag-and-drop or click to upload
- **File Support**: Images and videos
- **Real-time Results**:
  - Prediction (REAL/FAKE)
  - Confidence percentage
  - Probability breakdown
  - Video-specific metrics (frames analyzed, fake frames count)
- **Visual Feedback**:
  - Loading spinner during analysis
  - Color-coded results (green for real, red for fake)
  - Progress bar showing confidence
  - Error messages for troubleshooting

## Setup Instructions

### 1. Install Dependencies

```powershell
cd backend
pip install -r requirements.txt
```

### 2. Verify Model File

Ensure `best_model.pth` exists in the root directory:
```
Truthlens-main/
  ├── best_model.pth  ← Model file should be here
  ├── backend/
  └── User/
```

### 3. Test the Model

```powershell
cd backend
python test_detect.py
```

### 4. Start the Backend Server

```powershell
cd backend
python app.py
```

The server will start on `http://localhost:5000`

### 5. Access the Frontend

Open your browser and navigate to:
```
http://localhost:8000/User/Detection.html
```

(Make sure you have a web server running for the frontend files)

## Usage

1. **Open Detection.html** in your browser
2. **Upload a file**:
   - Click the upload area or drag and drop a file
   - Supports images (JPG, PNG, etc.) and videos (MP4, AVI, etc.)
3. **Click "Analyze"** button
4. **View results**:
   - See if the content is REAL or FAKE
   - Check confidence percentage
   - Review probability breakdown
   - For videos: see how many frames were analyzed

## API Reference

### POST /api/detect

**Request:**
```
Content-Type: multipart/form-data
Body: file (image or video)
```

**Response:**
```json
{
  "success": true,
  "prediction": "FAKE",
  "confidence": 87.5,
  "fake_probability": 87.5,
  "real_probability": 12.5,
  "file_type": "image",
  "filename": "example.jpg"
}
```

**For Videos:**
```json
{
  "success": true,
  "prediction": "FAKE",
  "confidence": 85.3,
  "fake_probability": 85.3,
  "real_probability": 14.7,
  "file_type": "video",
  "filename": "example.mp4",
  "frames_analyzed": 10,
  "fake_frames": 8,
  "real_frames": 2
}
```

## Model Details

- **Architecture**: ResNet-50 (pretrained backbone)
- **Task**: Binary classification (Real vs Fake)
- **Input**: 224x224 RGB images
- **Output**: Softmax probabilities for each class
- **Framework**: PyTorch
- **Normalization**: ImageNet statistics

## Troubleshooting

### Model not loading
- Check if `best_model.pth` exists in the correct location
- Verify the file is not corrupted
- Ensure PyTorch is installed correctly

### Backend server errors
- Make sure all dependencies are installed: `pip install -r requirements.txt`
- Check if port 5000 is available
- Review server logs for detailed error messages

### Frontend can't connect to backend
- Ensure backend is running on port 5000
- Check browser console for CORS errors
- Verify the API_URL in Detection.html points to `http://localhost:5000/api`

### Out of memory errors
- For videos: Reduce the number of frames analyzed (modify `num_frames` parameter)
- Use CPU instead of GPU if GPU memory is insufficient
- Process smaller files or resize videos before uploading

## File Structure

```
Truthlens-main/
├── best_model.pth                 # Trained model weights
├── backend/
│   ├── app.py                     # Flask API server
│   ├── inference.py               # ML model inference
│   ├── requirements.txt           # Python dependencies
│   ├── test_detect.py            # Testing script
│   └── README_DETECTION.md       # This file
└── User/
    └── Detection.html            # Frontend interface
```

## Notes

- The frontend design has been preserved - only functionality was added
- The model runs on the backend server, not in the browser
- Files are temporarily stored and immediately deleted after processing
- Maximum file size: 50 MB (configurable in app.py)
- Video analysis samples 10 frames by default (configurable in inference.py)
