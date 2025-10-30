"""
Simple script to test the detection API
"""
import requests
import sys

def test_detection(image_path):
    """Test the detection endpoint with an image"""
    url = 'http://127.0.0.1:5000/api/detect'
    
    print(f"Testing detection with: {image_path}")
    
    try:
        with open(image_path, 'rb') as f:
            files = {'file': f}
            response = requests.post(url, files=files)
        
        print(f"\nStatus Code: {response.status_code}")
        print(f"Response: {response.json()}")
        
        if response.status_code == 200:
            data = response.json()
            print(f"\n✅ SUCCESS!")
            print(f"Prediction: {data.get('prediction')}")
            print(f"Confidence: {data.get('confidence')}%")
            print(f"Real Probability: {data.get('real_probability')}%")
            print(f"Fake Probability: {data.get('fake_probability')}%")
            if data.get('heatmap'):
                print(f"Heatmap: Generated (length: {len(data.get('heatmap'))} chars)")
        else:
            print(f"\n❌ FAILED: {response.json()}")
            
    except FileNotFoundError:
        print(f"❌ Error: Image file not found: {image_path}")
    except requests.exceptions.ConnectionError:
        print("❌ Error: Cannot connect to server. Is it running on port 5000?")
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == '__main__':
    if len(sys.argv) > 1:
        test_detection(sys.argv[1])
    else:
        print("Usage: python test_upload.py <image_path>")
        print("\nTesting with a placeholder...")
        print("Please provide an actual image path to test.")
