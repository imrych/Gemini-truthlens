from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os
import sys
from werkzeug.utils import secure_filename
import traceback
import json
from datetime import datetime
import base64
import shutil

# Add backend directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gemini_analyzer import GeminiAnalyzer

# Try to import inference module for Grad-CAM
try:
    from inference import DeepfakeDetector
    model_path = os.path.join(os.path.dirname(__file__), '..', 'best_model.pth')
    print(f"[INFO] Attempting to load PyTorch model from: {model_path}")
    pytorch_model = DeepfakeDetector(model_path=model_path)
    print("[OK] PyTorch model loaded successfully for Grad-CAM!")
except KeyboardInterrupt:
    raise
except Exception as e:
    print(f"[WARNING] Could not load PyTorch model: {e}")
    print("[INFO] Continuing in Gemini-only mode (no real Grad-CAM)")
    pytorch_model = None

app = Flask(__name__)

# Configure CORS to allow file:// protocol and all origins
CORS(app, resources={
    r"/*": {
        "origins": "*",  # Allow all origins including file://
        "methods": ["GET", "POST", "OPTIONS"],
        "allow_headers": ["Content-Type"],
        "supports_credentials": False
    }
})

# Configuration
UPLOAD_FOLDER = 'uploads'
RESULTS_FOLDER = 'analysis_results'  # New folder for saving results
ALLOWED_IMAGE_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50 MB

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

# Create folders if they don't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)

# Initialize Gemini AI analyzer (replaces the PyTorch model)
try:
    gemini = GeminiAnalyzer()
    print("[OK] Gemini AI loaded successfully!")
    print("[OK] Using Gemini for deepfake detection and analysis")
except Exception as e:
    print(f"[ERROR] Error loading Gemini: {e}")
    gemini = None

def allowed_file(filename):
    """Check if file extension is allowed"""
    if '.' not in filename:
        return False
    ext = filename.rsplit('.', 1)[1].lower()
    return ext in ALLOWED_IMAGE_EXTENSIONS

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'ok',
        'gemini_loaded': gemini is not None and gemini.enabled,
        'detection_method': 'Gemini AI'
    })

@app.route('/api/detect', methods=['POST'])
def detect():
    """Detect deepfake in uploaded image using Gemini AI"""
    try:
        # Check if Gemini is loaded
        if gemini is None or not gemini.enabled:
            return jsonify({
                'error': 'Gemini AI not loaded. Please check API key configuration.'
            }), 500
        
        # Check if file is present
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Check if file is an allowed image
        if not allowed_file(file.filename):
            return jsonify({
                'error': f'File type not supported. Allowed: {", ".join(ALLOWED_IMAGE_EXTENSIONS)}'
            }), 400
        
        # Save file temporarily
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        try:
            # Run hybrid analysis: PyTorch for Grad-CAM + Gemini for detailed explanation
            print(f"Analyzing {filename} with hybrid approach...")
            
            # 1. Get Grad-CAM heatmap from PyTorch model (accurate detection)
            pytorch_result = None
            if pytorch_model:
                try:
                    pytorch_result = pytorch_model.predict_image(filepath, generate_heatmap=True)
                    print(f"[OK] PyTorch prediction: {pytorch_result.get('prediction')} ({pytorch_result.get('confidence')}%)")
                except Exception as e:
                    print(f"[WARNING] PyTorch model failed: {e}")
            
            # 2. Get detailed analysis from Gemini
            gemini_result = gemini.analyze_deepfake(filepath)
            
            if gemini_result.get('success'):
                result = {
                    'success': True,
                    'file_type': 'image',
                    'filename': filename,
                    # Use PyTorch prediction if available (more accurate), otherwise Gemini
                    'prediction': pytorch_result.get('prediction') if pytorch_result else gemini_result.get('prediction', 'UNKNOWN'),
                    'confidence': pytorch_result.get('confidence') if pytorch_result else gemini_result.get('confidence', 50.0),
                    'real_probability': pytorch_result.get('real_probability') if pytorch_result else gemini_result.get('real_probability', 50.0),
                    'fake_probability': pytorch_result.get('fake_probability') if pytorch_result else gemini_result.get('fake_probability', 50.0),
                    # Use Gemini's detailed analysis (better explanations)
                    'analysis': gemini_result.get('analysis', ''),
                    'reasoning': gemini_result.get('reasoning', ''),
                    'why_real': gemini_result.get('why_real', ''),
                    'why_fake': gemini_result.get('why_fake', ''),
                    'indicators': gemini_result.get('indicators', []),
                    'suspicious_areas': gemini_result.get('suspicious_areas', []),
                    'technical_analysis': gemini_result.get('technical_analysis', {}),
                    'gemini_enabled': True,
                    'detection_method': 'Hybrid (PyTorch + Gemini AI)' if pytorch_result else 'Gemini AI'
                }
                
                # Use PyTorch Grad-CAM heatmap (real attention map) if available
                if pytorch_result and 'heatmap' in pytorch_result:
                    result['heatmap'] = pytorch_result['heatmap']
                    print("[OK] Using PyTorch Grad-CAM heatmap")
                elif 'heatmap' in gemini_result:
                    result['heatmap'] = gemini_result['heatmap']
                    print("[OK] Using Gemini overlay heatmap")
                
                print(f"\n=== SENDING RESPONSE TO CLIENT ===")
                print(f"Success: {result.get('success')}")
                print(f"Prediction: {result.get('prediction')}")
                print(f"Confidence: {result.get('confidence')}")
                print(f"Real Prob: {result.get('real_probability')}")
                print(f"Fake Prob: {result.get('fake_probability')}")
                print(f"Has Heatmap: {'heatmap' in result}")
                print(f"Detection Method: {result.get('detection_method')}")
                print(f"====================================\n")
                
                return jsonify(result), 200
            else:
                return jsonify({
                    'error': gemini_result.get('error', 'Analysis failed'),
                    'success': False
                }), 500
            
        except Exception as e:
            error_trace = traceback.format_exc()
            print(f"Error during Gemini analysis: {error_trace}")
            return jsonify({
                'error': str(e),
                'success': False
            }), 500
        finally:
            # Clean up uploaded file
            if os.path.exists(filepath):
                try:
                    os.remove(filepath)
                except:
                    pass
    
    except Exception as e:
        error_trace = traceback.format_exc()
        print(f"Error in detect endpoint: {error_trace}")
        return jsonify({
            'error': str(e),
            'success': False
        }), 500

@app.route('/api/detect/batch', methods=['POST'])
def detect_batch():
    """Detect deepfake in multiple images using Gemini AI"""
    try:
        if gemini is None or not gemini.enabled:
            return jsonify({
                'error': 'Gemini AI not loaded. Please check API key configuration.'
            }), 500
        
        if 'files' not in request.files:
            return jsonify({'error': 'No files provided'}), 400
        
        files = request.files.getlist('files')
        
        if not files or len(files) == 0:
            return jsonify({'error': 'No files selected'}), 400
        
        results = []
        
        for file in files:
            if file.filename == '':
                continue
            
            if not allowed_file(file.filename):
                results.append({
                    'filename': file.filename,
                    'error': 'Unsupported file type',
                    'success': False
                })
                continue
            
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            try:
                # Run Gemini AI analysis
                gemini_result = gemini.analyze_deepfake(filepath)
                
                if gemini_result.get('success'):
                    result = {
                        'success': True,
                        'filename': filename,
                        'prediction': gemini_result.get('prediction', 'UNKNOWN'),
                        'confidence': gemini_result.get('confidence', 50.0),
                        'real_probability': gemini_result.get('real_probability', 50.0),
                        'fake_probability': gemini_result.get('fake_probability', 50.0),
                    }
                    results.append(result)
                else:
                    results.append({
                        'filename': filename,
                        'error': gemini_result.get('error', 'Analysis failed'),
                        'success': False
                    })
                
            except Exception as e:
                results.append({
                    'filename': filename,
                    'error': str(e),
                    'success': False
                })
            
            finally:
                if os.path.exists(filepath):
                    try:
                        os.remove(filepath)
                    except:
                        pass
        
        return jsonify({
            'results': results,
            'total': len(results)
        }), 200
    
    except Exception as e:
        error_trace = traceback.format_exc()
        print(f"Error in batch detect endpoint: {error_trace}")
        return jsonify({
            'error': str(e),
            'success': False
        }), 500

@app.route('/')
def index():
    """Serve the Detection.html page"""
    user_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'User')
    return send_from_directory(user_dir, 'Detection.html')

@app.route('/User/<path:filename>')
def serve_user_files(filename):
    """Serve files from User directory"""
    user_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'User')
    return send_from_directory(user_dir, filename)

@app.route('/static/<path:filename>')
def serve_static_files(filename):
    """Serve files from static directory"""
    static_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'static')
    return send_from_directory(static_dir, filename)

@app.route('/backend/<path:filename>')
def serve_backend_files(filename):
    """Serve files from backend directory"""
    backend_dir = os.path.dirname(__file__)
    return send_from_directory(backend_dir, filename)

@app.route('/pages/<path:filename>')
def serve_pages_files(filename):
    """Serve files from pages directory"""
    pages_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'pages')
    return send_from_directory(pages_dir, filename)

@app.route('/assets/<path:filename>')
def serve_assets_files(filename):
    """Serve files from assets directory"""
    assets_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'assets')
    return send_from_directory(assets_dir, filename)

if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5001, use_reloader=False)
