"""
Test script for images in test_outputs_batch folder
Tests the actual images stored in test_outputs_batch/fake and test_outputs_batch/real
"""
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.inference import DeepfakeDetector
import time

def test_batch_images():
    """Test images from test_outputs_batch folder"""
    print("\n" + "=" * 80)
    print("  TESTING IMAGES FROM test_outputs_batch FOLDER")
    print("=" * 80)
    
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
    
    # Define test directories
    base_dir = os.path.join(os.path.dirname(__file__), 'test_outputs_batch')
    fake_dir = os.path.join(base_dir, 'fake')
    real_dir = os.path.join(base_dir, 'real')
    
    # Get all images
    fake_images = []
    real_images = []
    
    if os.path.exists(fake_dir):
        fake_images = [os.path.join(fake_dir, f) for f in os.listdir(fake_dir) 
                       if f.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp'))]
    
    if os.path.exists(real_dir):
        real_images = [os.path.join(real_dir, f) for f in os.listdir(real_dir) 
                       if f.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp'))]
    
    print(f"\n[2] Found Images:")
    print(f"    Fake images: {len(fake_images)}")
    print(f"    Real images: {len(real_images)}")
    print(f"    Total: {len(fake_images) + len(real_images)}")
    
    # Statistics
    fake_correct = 0
    fake_incorrect = 0
    real_correct = 0
    real_incorrect = 0
    
    print("\n[3] Testing FAKE Images...")
    print("-" * 80)
    
    for i, img_path in enumerate(fake_images, 1):
        filename = os.path.basename(img_path)
        print(f"\n  [{i}/{len(fake_images)}] {filename[:50]}...")
        
        try:
            result = detector.predict_image(img_path, generate_heatmap=False)
            
            prediction = result['prediction']
            confidence = result['confidence']
            
            is_correct = (prediction == 'FAKE')
            status = "✓ CORRECT" if is_correct else "✗ WRONG"
            
            print(f"      Prediction: {prediction} ({confidence}%)")
            print(f"      Status: {status}")
            
            if is_correct:
                fake_correct += 1
            else:
                fake_incorrect += 1
                
        except Exception as e:
            print(f"      ✗ Error: {e}")
            fake_incorrect += 1
    
    print("\n" + "-" * 80)
    print("[4] Testing REAL Images...")
    print("-" * 80)
    
    for i, img_path in enumerate(real_images, 1):
        filename = os.path.basename(img_path)
        print(f"\n  [{i}/{len(real_images)}] {filename[:50]}...")
        
        try:
            result = detector.predict_image(img_path, generate_heatmap=False)
            
            prediction = result['prediction']
            confidence = result['confidence']
            
            is_correct = (prediction == 'REAL')
            status = "✓ CORRECT" if is_correct else "✗ WRONG"
            
            print(f"      Prediction: {prediction} ({confidence}%)")
            print(f"      Status: {status}")
            
            if is_correct:
                real_correct += 1
            else:
                real_incorrect += 1
                
        except Exception as e:
            print(f"      ✗ Error: {e}")
            real_incorrect += 1
    
    # Calculate statistics
    total_fake = len(fake_images)
    total_real = len(real_images)
    total_images = total_fake + total_real
    total_correct = fake_correct + real_correct
    total_incorrect = fake_incorrect + real_incorrect
    
    fake_accuracy = (fake_correct / total_fake * 100) if total_fake > 0 else 0
    real_accuracy = (real_correct / total_real * 100) if total_real > 0 else 0
    overall_accuracy = (total_correct / total_images * 100) if total_images > 0 else 0
    
    # Display results
    print("\n" + "=" * 80)
    print("  FINAL RESULTS")
    print("=" * 80)
    
    print(f"\n📊 FAKE IMAGES ({total_fake} total):")
    print(f"   ✓ Correctly identified as FAKE: {fake_correct}")
    print(f"   ✗ Incorrectly identified as REAL: {fake_incorrect}")
    print(f"   Accuracy: {fake_accuracy:.1f}%")
    
    print(f"\n📊 REAL IMAGES ({total_real} total):")
    print(f"   ✓ Correctly identified as REAL: {real_correct}")
    print(f"   ✗ Incorrectly identified as FAKE: {real_incorrect}")
    print(f"   Accuracy: {real_accuracy:.1f}%")
    
    print(f"\n📊 OVERALL PERFORMANCE:")
    print(f"   Total Images Tested: {total_images}")
    print(f"   Total Correct: {total_correct}")
    print(f"   Total Incorrect: {total_incorrect}")
    print(f"   Overall Accuracy: {overall_accuracy:.1f}%")
    
    print("\n" + "=" * 80)
    
    # Interpretation
    if overall_accuracy >= 90:
        print("  🎯 EXCELLENT: Model is performing very well!")
    elif overall_accuracy >= 70:
        print("  ✓ GOOD: Model is performing reasonably well")
    elif overall_accuracy >= 50:
        print("  ⚠ FAIR: Model performance is average, may need improvement")
    else:
        print("  ✗ POOR: Model needs significant improvement or retraining")
    
    print("=" * 80 + "\n")

if __name__ == "__main__":
    test_batch_images()
