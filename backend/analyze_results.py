"""
Analyze test results from the batch testing
Provides detailed accuracy metrics based on generated heatmaps
"""
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.inference import DeepfakeDetector

def analyze_batch_results():
    """Analyze the batch test results"""
    print("\n" + "=" * 80)
    print("  DEEPFAKE DETECTION - BATCH ANALYSIS")
    print("=" * 80)
    
    # Initialize model
    try:
        model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'best_model.pth')
        print(f"\n[1] Loading Model...")
        detector = DeepfakeDetector(model_path=model_path)
        print("    ✓ Model loaded successfully (EfficientNet-B4)")
    except Exception as e:
        print(f"    ✗ Error loading model: {e}")
        return
    
    # Get image paths
    base_path = os.path.dirname(__file__)
    fake_dir = os.path.join(os.path.dirname(base_path), 'static', 'fake')
    real_dir = os.path.join(os.path.dirname(base_path), 'static', 'real')
    
    # Get all images
    fake_images = [os.path.join(fake_dir, f) for f in os.listdir(fake_dir) 
                   if f.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp'))][:20]
    real_images = [os.path.join(real_dir, f) for f in os.listdir(real_dir) 
                   if f.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp'))][:20]
    
    print(f"\n[2] Analyzing Images...")
    print(f"    Fake images: {len(fake_images)}")
    print(f"    Real images: {len(real_images)}")
    print("-" * 80)
    
    # Test fake images
    fake_correct = 0
    fake_results = []
    
    print("\n    Testing FAKE images...")
    for i, img_path in enumerate(fake_images, 1):
        try:
            result = detector.predict_image(img_path, generate_heatmap=False)
            is_correct = result['prediction'] == 'FAKE'
            if is_correct:
                fake_correct += 1
            
            fake_results.append({
                'file': os.path.basename(img_path),
                'prediction': result['prediction'],
                'confidence': result['confidence'],
                'correct': is_correct
            })
            
            status = "✓" if is_correct else "✗"
            print(f"       [{i:2d}/20] {status} {os.path.basename(img_path)[:40]:40s} -> {result['prediction']:5s} ({result['confidence']:5.1f}%)")
        except Exception as e:
            print(f"       [{i:2d}/20] ✗ Error: {str(e)[:50]}")
    
    # Test real images
    real_correct = 0
    real_results = []
    
    print("\n    Testing REAL images...")
    for i, img_path in enumerate(real_images, 1):
        try:
            result = detector.predict_image(img_path, generate_heatmap=False)
            is_correct = result['prediction'] == 'REAL'
            if is_correct:
                real_correct += 1
            
            real_results.append({
                'file': os.path.basename(img_path),
                'prediction': result['prediction'],
                'confidence': result['confidence'],
                'correct': is_correct
            })
            
            status = "✓" if is_correct else "✗"
            print(f"       [{i:2d}/20] {status} {os.path.basename(img_path)[:40]:40s} -> {result['prediction']:5s} ({result['confidence']:5.1f}%)")
        except Exception as e:
            print(f"       [{i:2d}/20] ✗ Error: {str(e)[:50]}")
    
    # Calculate statistics
    total_images = len(fake_images) + len(real_images)
    total_correct = fake_correct + real_correct
    overall_accuracy = (total_correct / total_images * 100) if total_images > 0 else 0
    fake_accuracy = (fake_correct / len(fake_images) * 100) if fake_images else 0
    real_accuracy = (real_correct / len(real_images) * 100) if real_images else 0
    
    # Display results
    print("\n" + "=" * 80)
    print("  RESULTS SUMMARY")
    print("=" * 80)
    print(f"\n  📊 FAKE Images (Expected: FAKE)")
    print(f"     Correct: {fake_correct}/{len(fake_images)}")
    print(f"     Accuracy: {fake_accuracy:.1f}%")
    
    print(f"\n  📊 REAL Images (Expected: REAL)")
    print(f"     Correct: {real_correct}/{len(real_images)}")
    print(f"     Accuracy: {real_accuracy:.1f}%")
    
    print(f"\n  📈 OVERALL PERFORMANCE")
    print(f"     Total Images: {total_images}")
    print(f"     Total Correct: {total_correct}")
    print(f"     Overall Accuracy: {overall_accuracy:.1f}%")
    
    # Performance assessment
    print(f"\n  🎯 ASSESSMENT:")
    if overall_accuracy >= 90:
        print(f"     ✓ EXCELLENT - Model performs very well!")
    elif overall_accuracy >= 75:
        print(f"     ✓ GOOD - Model performs reasonably well")
    elif overall_accuracy >= 60:
        print(f"     ⚠ FAIR - Model needs improvement")
    else:
        print(f"     ✗ POOR - Model needs retraining")
    
    print("\n" + "=" * 80 + "\n")
    
    # Save detailed report
    report_path = os.path.join(base_path, 'test_report.txt')
    with open(report_path, 'w') as f:
        f.write("DEEPFAKE DETECTION TEST REPORT\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Total Images Tested: {total_images}\n")
        f.write(f"Overall Accuracy: {overall_accuracy:.1f}%\n\n")
        
        f.write("FAKE Images Results:\n")
        f.write("-" * 80 + "\n")
        for r in fake_results:
            status = "CORRECT" if r['correct'] else "WRONG"
            f.write(f"{r['file']:50s} | {r['prediction']:5s} | {r['confidence']:5.1f}% | {status}\n")
        f.write(f"\nFake Accuracy: {fake_accuracy:.1f}%\n\n")
        
        f.write("REAL Images Results:\n")
        f.write("-" * 80 + "\n")
        for r in real_results:
            status = "CORRECT" if r['correct'] else "WRONG"
            f.write(f"{r['file']:50s} | {r['prediction']:5s} | {r['confidence']:5.1f}% | {status}\n")
        f.write(f"\nReal Accuracy: {real_accuracy:.1f}%\n")
    
    print(f"  📝 Detailed report saved to: test_report.txt\n")

if __name__ == "__main__":
    analyze_batch_results()
