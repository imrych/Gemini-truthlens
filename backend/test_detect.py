import sys
import os

# Add parent directory to path to import inference module
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.inference import DeepfakeDetector

def test_model():
    """Test the deepfake detection model"""
    print("=" * 60)
    print("Testing Deepfake Detection Model")
    print("=" * 60)
    
    # Initialize model
    try:
        model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'best_model.pth')
        print(f"\n1. Loading model from: {model_path}")
        detector = DeepfakeDetector(model_path=model_path)
        print("✓ Model loaded successfully!")
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        return
    
    # Test with a sample image
    print("\n2. Testing image detection...")
    print("   Please provide a test image path or press Enter to skip:")
    image_path = input("   Image path: ").strip()
    
    if image_path and os.path.exists(image_path):
        try:
            result = detector.predict_image(image_path)
            print(f"\n   Results:")
            print(f"   - Prediction: {result['prediction']}")
            print(f"   - Confidence: {result['confidence']}%")
            print(f"   - Real Probability: {result['real_probability']}%")
            print(f"   - Fake Probability: {result['fake_probability']}%")
        except Exception as e:
            print(f"   ✗ Error during prediction: {e}")
    else:
        print("   Skipped image test")
    
    # Test with a sample video
    print("\n3. Testing video detection...")
    print("   Please provide a test video path or press Enter to skip:")
    video_path = input("   Video path: ").strip()
    
    if video_path and os.path.exists(video_path):
        try:
            result = detector.predict_video(video_path)
            print(f"\n   Results:")
            print(f"   - Prediction: {result['prediction']}")
            print(f"   - Confidence: {result['confidence']}%")
            print(f"   - Real Probability: {result['real_probability']}%")
            print(f"   - Fake Probability: {result['fake_probability']}%")
            print(f"   - Frames Analyzed: {result['frames_analyzed']}")
            print(f"   - Fake Frames: {result['fake_frames']}")
            print(f"   - Real Frames: {result['real_frames']}")
        except Exception as e:
            print(f"   ✗ Error during prediction: {e}")
    else:
        print("   Skipped video test")
    
    print("\n" + "=" * 60)
    print("Test Complete!")
    print("=" * 60)

if __name__ == "__main__":
    test_model()
