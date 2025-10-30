# TruthLens - Deepfake Detection Setup Complete! 🎉

## What Was Added

I've successfully integrated the machine learning model into your Detection.html page. Here's what was implemented:

### Backend Files Created:
1. **`backend/app.py`** - Flask REST API server
2. **`backend/inference.py`** - ML model inference engine
3. **`backend/requirements.txt`** - Python dependencies
4. **`backend/test_detect.py`** - Testing script
5. **`backend/README_DETECTION.md`** - Detailed documentation

### Frontend Updated:
1. **`User/Detection.html`** - Enhanced with ML integration (frontend design preserved!)

### Startup Script:
1. **`start_backend.ps1`** - PowerShell script to launch the server

## Quick Start Guide

### Step 1: Install Dependencies

Open PowerShell in the project directory and run:

```powershell
cd backend
pip install -r requirements.txt
```

This will install:
- Flask (web framework)
- PyTorch (ML framework)
- OpenCV (video processing)
- Pillow (image processing)
- And other required packages

### Step 2: Start the Backend Server

Option A - Using the startup script (Recommended):
```powershell
.\start_backend.ps1
```

Option B - Manual start:
```powershell
cd backend
python app.py
```

The server will start at: **http://localhost:5000**

### Step 3: Open the Frontend

Open Detection.html in your browser. You'll need a local web server running (like the one you're already using for your other pages).

Navigate to: `http://localhost:<your-port>/User/Detection.html`

## How to Use

1. **Upload a file**: Click or drag-and-drop an image/video
2. **Click "Analyze"**: The file will be sent to the ML model
3. **View results**: 
   - See if it's REAL or FAKE
   - Check confidence percentage
   - View probability breakdown
   - For videos: see frame analysis details

## Features Implemented

### Image Detection
- Upload any image (JPG, PNG, GIF, BMP)
- Get instant prediction with confidence score
- See real vs fake probability breakdown

### Video Detection  
- Upload videos (MP4, AVI, MOV, MKV, WEBM)
- Analyzes 10 frames throughout the video
- Shows how many frames were detected as fake
- Provides aggregate prediction

### User Interface
- ✅ Drag-and-drop upload
- ✅ File type validation
- ✅ Loading animation during analysis
- ✅ Color-coded results (green=real, red=fake)
- ✅ Progress bar visualization
- ✅ Error handling with helpful messages
- ✅ **Original frontend design preserved!**

## Testing

To test the model without the web interface:

```powershell
cd backend
python test_detect.py
```

This will let you test individual images or videos from the command line.

## API Endpoints

Your backend now provides these endpoints:

- `GET /api/health` - Check server status
- `POST /api/detect` - Analyze single file
- `POST /api/detect/batch` - Analyze multiple files

## Model Details

- **Architecture**: ResNet-50
- **Task**: Binary classification (Real vs Fake)
- **Input Size**: 224x224 pixels
- **Framework**: PyTorch
- **Model File**: `best_model.pth` (must be in root directory)

## Troubleshooting

### "Model not found" error
- Make sure `best_model.pth` is in the root `Truthlens-main/` directory
- Check the file isn't corrupted

### "Cannot connect to server" error
- Ensure backend is running on port 5000
- Check firewall settings
- Verify the API_URL in Detection.html

### Dependencies installation issues
- Try: `pip install --upgrade pip`
- Then retry: `pip install -r requirements.txt`
- If PyTorch fails, visit: https://pytorch.org/get-started/locally/

### Out of memory
- Close other applications
- For videos, the script analyzes only 10 frames (configurable in `inference.py`)

## File Structure

```
Truthlens-main/
├── best_model.pth              # ← ML model weights (must exist)
├── start_backend.ps1           # ← NEW: Easy startup script
├── backend/
│   ├── app.py                  # ← NEW: API server
│   ├── inference.py            # ← NEW: ML inference
│   ├── requirements.txt        # ← NEW: Dependencies
│   ├── test_detect.py         # ← NEW: Testing script
│   └── README_DETECTION.md    # ← NEW: Documentation
└── User/
    └── Detection.html         # ← UPDATED: Now with ML!
```

## Next Steps

1. Install dependencies: `pip install -r backend/requirements.txt`
2. Start server: `.\start_backend.ps1`
3. Open Detection.html in browser
4. Try uploading an image or video!

## Notes

- The frontend design was **not changed** - only functionality was added
- Files are processed server-side and immediately deleted
- Maximum file size: 50 MB (configurable)
- The model uses GPU if available, otherwise CPU
- All processing happens on your local machine - nothing is sent to external servers

---

Need help? Check `backend/README_DETECTION.md` for detailed documentation!
