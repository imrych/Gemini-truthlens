"""
Quick test script to verify the deepfake detection setup
"""
import os
import sys

def check_setup():
    """Check if all components are properly set up"""
    print("=" * 70)
    print("TruthLens Deepfake Detection - Setup Verification")
    print("=" * 70)
    print()
    
    all_good = True
    
    # Check 1: Python version
    print("1. Checking Python version...")
    version = sys.version_info
    if version.major >= 3 and version.minor >= 7:
        print(f"   ✓ Python {version.major}.{version.minor}.{version.micro} (OK)")
    else:
        print(f"   ✗ Python {version.major}.{version.minor}.{version.micro} (Need 3.7+)")
        all_good = False
    print()
    
    # Check 2: Required packages
    print("2. Checking required packages...")
    packages = {
        'flask': 'Flask',
        'flask_cors': 'Flask-CORS',
        'torch': 'PyTorch',
        'torchvision': 'TorchVision',
        'PIL': 'Pillow',
        'cv2': 'OpenCV',
        'numpy': 'NumPy'
    }
    
    for module, name in packages.items():
        try:
            __import__(module)
            print(f"   ✓ {name}")
        except ImportError:
            print(f"   ✗ {name} (not installed)")
            all_good = False
    print()
    
    # Check 3: Model file
    print("3. Checking model file...")
    model_path = os.path.join(os.path.dirname(__file__), '..', 'best_model.pth')
    if os.path.exists(model_path):
        size_mb = os.path.getsize(model_path) / (1024 * 1024)
        print(f"   ✓ best_model.pth found ({size_mb:.1f} MB)")
    else:
        print(f"   ✗ best_model.pth not found at: {model_path}")
        all_good = False
    print()
    
    # Check 4: Backend files
    print("4. Checking backend files...")
    backend_files = ['app.py', 'inference.py', 'requirements.txt']
    backend_dir = os.path.dirname(__file__)
    
    for file in backend_files:
        filepath = os.path.join(backend_dir, file)
        if os.path.exists(filepath):
            print(f"   ✓ {file}")
        else:
            print(f"   ✗ {file} (missing)")
            all_good = False
    print()
    
    # Check 5: Frontend file
    print("5. Checking frontend file...")
    detection_html = os.path.join(os.path.dirname(__file__), '..', 'User', 'Detection.html')
    if os.path.exists(detection_html):
        print(f"   ✓ Detection.html")
    else:
        print(f"   ✗ Detection.html (missing)")
        all_good = False
    print()
    
    # Check 6: Try loading the model
    print("6. Testing model loading...")
    try:
        from inference import DeepfakeDetector
        model_path = os.path.join(os.path.dirname(__file__), '..', 'best_model.pth')
        detector = DeepfakeDetector(model_path=model_path)
        print(f"   ✓ Model loaded successfully")
        
        # Check device
        device = str(detector.device)
        if 'cuda' in device:
            print(f"   ✓ Using GPU: {device}")
        else:
            print(f"   ✓ Using CPU: {device}")
    except Exception as e:
        print(f"   ✗ Error loading model: {e}")
        all_good = False
    print()
    
    # Final result
    print("=" * 70)
    if all_good:
        print("✓ ALL CHECKS PASSED!")
        print()
        print("Your setup is ready! To start the server:")
        print("  1. Run: python app.py")
        print("  2. Open Detection.html in your browser")
        print("  3. Upload an image or video to test")
    else:
        print("✗ SOME CHECKS FAILED")
        print()
        print("Please fix the issues above and try again.")
        print("If packages are missing, run: pip install -r requirements.txt")
    print("=" * 70)
    print()
    
    return all_good

if __name__ == "__main__":
    check_setup()
