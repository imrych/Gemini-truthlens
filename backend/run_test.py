"""
Test script to verify model and Grad-CAM integration
Tests both fake and real images with visualization
"""
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.inference import DeepfakeDetector
import base64

def save_heatmap(heatmap_base64, output_path):
    """Save the base64 heatmap to a file"""
    if heatmap_base64:
        # Remove data URL prefix if present
        if ',' in heatmap_base64:
            heatmap_base64 = heatmap_base64.split(',')[1]
        
        # Decode and save
        img_data = base64.b64decode(heatmap_base64)
        with open(output_path, 'wb') as f:
            f.write(img_data)
        return True
    return False

def test_detection():
    """Test the deepfake detection with Grad-CAM"""
    print("\n" + "=" * 70)
    print("  DEEPFAKE DETECTION + GRAD-CAM TEST")
    print("=" * 70)
    
    # Initialize model
    try:
        model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'best_model.pth')
        print(f"\n[1] Loading Model...")
        print(f"    Path: {model_path}")
        detector = DeepfakeDetector(model_path=model_path)
        print("    ✓ Model loaded successfully (EfficientNet-B4)")
    except Exception as e:
        print(f"    ✗ Error loading model: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Test images
    test_cases = [
        {
            'name': 'FAKE Image',
            'path': os.path.join(os.path.dirname(os.path.dirname(__file__)), 'static', 'fake', '1-fake.png'),
            'expected': 'FAKE'
        },
        {
            'name': 'REAL Image',
            'path': os.path.join(os.path.dirname(os.path.dirname(__file__)), 'static', 'real', '1-real.JPG'),
            'expected': 'REAL'
        }
    ]
    
    # Create output directory for heatmaps
    output_dir = os.path.join(os.path.dirname(__file__), 'test_outputs')
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n[2] Running Detection Tests...")
    print("-" * 70)
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n    Test {i}: {test_case['name']}")
        print(f"    File: {os.path.basename(test_case['path'])}")
        
        if not os.path.exists(test_case['path']):
            print(f"    ✗ Image file not found!")
            continue
        
        try:
            # Run detection WITH Grad-CAM
            print("    Processing...")
            result = detector.predict_image(test_case['path'], generate_heatmap=True)
            
            # Display results
            print(f"\n    📊 RESULTS:")
            print(f"       Prediction:      {result['prediction']}")
            print(f"       Confidence:      {result['confidence']}%")
            print(f"       Real Prob:       {result['real_probability']}%")
            print(f"       Fake Prob:       {result['fake_probability']}%")
            
            # Check if prediction matches expected
            if result['prediction'] == test_case['expected']:
                print(f"       Status:          ✓ CORRECT")
            else:
                print(f"       Status:          ⚠ Expected {test_case['expected']}")
            
            # Save heatmap
            if 'heatmap' in result and result['heatmap']:
                heatmap_filename = f"heatmap_{test_case['expected'].lower()}_{i}.png"
                heatmap_path = os.path.join(output_dir, heatmap_filename)
                
                if save_heatmap(result['heatmap'], heatmap_path):
                    print(f"       Grad-CAM:        ✓ Generated")
                    print(f"       Saved to:        {heatmap_filename}")
                else:
                    print(f"       Grad-CAM:        ✗ Failed to save")
            else:
                print(f"       Grad-CAM:        ✗ Not generated")
            
        except Exception as e:
            print(f"    ✗ Error during detection: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "=" * 70)
    print("  TEST COMPLETE")
    print(f"  Heatmaps saved in: {output_dir}")
    print("=" * 70 + "\n")

if __name__ == "__main__":
    test_detection()
