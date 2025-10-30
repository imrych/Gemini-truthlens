"""
Comprehensive Model Accuracy Test
Tests 20 real and 20 fake images to evaluate model performance
"""
import sys
import os
import time

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.inference import DeepfakeDetector
import base64
from pathlib import Path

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

def test_batch():
    """Test model accuracy with 20 real and 20 fake images"""
    print("\n" + "=" * 80)
    print("  DEEPFAKE DETECTION MODEL - ACCURACY TEST")
    print("  Testing 20 REAL + 20 FAKE images")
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
    
    # Get test images
    base_dir = os.path.dirname(os.path.dirname(__file__))
    fake_dir = os.path.join(base_dir, 'static', 'fake')
    real_dir = os.path.join(base_dir, 'static', 'real')
    
    # Get 20 images from each folder
    fake_images = sorted([f for f in os.listdir(fake_dir) if os.path.isfile(os.path.join(fake_dir, f))])[:20]
    real_images = sorted([f for f in os.listdir(real_dir) if os.path.isfile(os.path.join(real_dir, f))])[:20]
    
    print(f"\n[2] Test Dataset:")
    print(f"    Fake images: {len(fake_images)}")
    print(f"    Real images: {len(real_images)}")
    print(f"    Total: {len(fake_images) + len(real_images)}")
    
    # Create output directory for heatmaps
    output_dir = os.path.join(os.path.dirname(__file__), 'test_outputs_batch')
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'fake'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'real'), exist_ok=True)
    
    # Statistics
    stats = {
        'fake': {'correct': 0, 'incorrect': 0, 'total': 0, 'confidence_sum': 0},
        'real': {'correct': 0, 'incorrect': 0, 'total': 0, 'confidence_sum': 0}
    }
    
    print("\n[3] Running Tests...")
    print("-" * 80)
    
    # Test FAKE images
    print("\n    Testing FAKE Images:")
    print("    " + "-" * 76)
    for i, img_name in enumerate(fake_images, 1):
        img_path = os.path.join(fake_dir, img_name)
        
        try:
            result = detector.predict_image(img_path, generate_heatmap=True)
            
            prediction = result['prediction']
            confidence = result['confidence']
            is_correct = prediction == 'FAKE'
            
            # Update statistics
            stats['fake']['total'] += 1
            stats['fake']['confidence_sum'] += confidence
            if is_correct:
                stats['fake']['correct'] += 1
                status = "✓"
                status_text = "CORRECT"
            else:
                stats['fake']['incorrect'] += 1
                status = "✗"
                status_text = "WRONG"
            
            # Print result
            print(f"    [{i:2d}/20] {img_name:30s} → {prediction:4s} ({confidence:5.1f}%) {status} {status_text}")
            
            # Save heatmap
            if 'heatmap' in result and result['heatmap']:
                heatmap_path = os.path.join(output_dir, 'fake', f"{Path(img_name).stem}_heatmap.png")
                save_heatmap(result['heatmap'], heatmap_path)
            
        except Exception as e:
            print(f"    [{i:2d}/20] {img_name:30s} → ERROR: {str(e)[:30]}")
    
    # Test REAL images
    print("\n    Testing REAL Images:")
    print("    " + "-" * 76)
    for i, img_name in enumerate(real_images, 1):
        img_path = os.path.join(real_dir, img_name)
        
        try:
            result = detector.predict_image(img_path, generate_heatmap=True)
            
            prediction = result['prediction']
            confidence = result['confidence']
            is_correct = prediction == 'REAL'
            
            # Update statistics
            stats['real']['total'] += 1
            stats['real']['confidence_sum'] += confidence
            if is_correct:
                stats['real']['correct'] += 1
                status = "✓"
                status_text = "CORRECT"
            else:
                stats['real']['incorrect'] += 1
                status = "✗"
                status_text = "WRONG"
            
            # Print result
            print(f"    [{i:2d}/20] {img_name:30s} → {prediction:4s} ({confidence:5.1f}%) {status} {status_text}")
            
            # Save heatmap
            if 'heatmap' in result and result['heatmap']:
                heatmap_path = os.path.join(output_dir, 'real', f"{Path(img_name).stem}_heatmap.png")
                save_heatmap(result['heatmap'], heatmap_path)
            
        except Exception as e:
            print(f"    [{i:2d}/20] {img_name:30s} → ERROR: {str(e)[:30]}")
    
    # Calculate final statistics
    print("\n" + "=" * 80)
    print("  RESULTS SUMMARY")
    print("=" * 80)
    
    total_correct = stats['fake']['correct'] + stats['real']['correct']
    total_tests = stats['fake']['total'] + stats['real']['total']
    overall_accuracy = (total_correct / total_tests * 100) if total_tests > 0 else 0
    
    fake_accuracy = (stats['fake']['correct'] / stats['fake']['total'] * 100) if stats['fake']['total'] > 0 else 0
    real_accuracy = (stats['real']['correct'] / stats['real']['total'] * 100) if stats['real']['total'] > 0 else 0
    
    fake_avg_confidence = (stats['fake']['confidence_sum'] / stats['fake']['total']) if stats['fake']['total'] > 0 else 0
    real_avg_confidence = (stats['real']['confidence_sum'] / stats['real']['total']) if stats['real']['total'] > 0 else 0
    
    print(f"\n  📊 FAKE Images:")
    print(f"     Correct:     {stats['fake']['correct']}/{stats['fake']['total']} ({fake_accuracy:.1f}%)")
    print(f"     Incorrect:   {stats['fake']['incorrect']}/{stats['fake']['total']}")
    print(f"     Avg Confidence: {fake_avg_confidence:.1f}%")
    
    print(f"\n  📊 REAL Images:")
    print(f"     Correct:     {stats['real']['correct']}/{stats['real']['total']} ({real_accuracy:.1f}%)")
    print(f"     Incorrect:   {stats['real']['incorrect']}/{stats['real']['total']}")
    print(f"     Avg Confidence: {real_avg_confidence:.1f}%")
    
    print(f"\n  🎯 OVERALL ACCURACY:")
    print(f"     Total Correct:   {total_correct}/{total_tests}")
    print(f"     Accuracy:        {overall_accuracy:.1f}%")
    
    # Performance rating
    print(f"\n  📈 PERFORMANCE RATING:")
    if overall_accuracy >= 90:
        rating = "⭐⭐⭐⭐⭐ EXCELLENT"
    elif overall_accuracy >= 80:
        rating = "⭐⭐⭐⭐ VERY GOOD"
    elif overall_accuracy >= 70:
        rating = "⭐⭐⭐ GOOD"
    elif overall_accuracy >= 60:
        rating = "⭐⭐ FAIR"
    else:
        rating = "⭐ NEEDS IMPROVEMENT"
    print(f"     {rating}")
    
    print(f"\n  📁 Heatmaps saved in: {output_dir}")
    print("=" * 80 + "\n")

if __name__ == "__main__":
    start_time = time.time()
    test_batch()
    elapsed = time.time() - start_time
    print(f"  Test completed in {elapsed:.1f} seconds\n")
