"""
Setup script for Gemini AI integration
Installs required packages and configures API key
"""
import subprocess
import sys
import os

def install_package(package):
    """Install a Python package"""
    try:
        print(f"Installing {package}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        print(f"✓ {package} installed successfully")
        return True
    except Exception as e:
        print(f"✗ Error installing {package}: {e}")
        return False

def setup_gemini():
    """Setup Gemini AI integration"""
    print("\n" + "=" * 70)
    print("  GEMINI AI INTEGRATION SETUP")
    print("=" * 70)
    
    # Install google-generativeai
    print("\n[1] Installing required packages...")
    success = install_package("google-generativeai")
    
    if not success:
        print("\n✗ Failed to install google-generativeai")
        return False
    
    # Get API key
    print("\n[2] Gemini API Key Configuration")
    print("-" * 70)
    print("To use Gemini AI, you need an API key from Google AI Studio")
    print("Get your free API key at: https://makersuite.google.com/app/apikey")
    print()
    
    api_key = input("Enter your Gemini API key (or press Enter to skip): ").strip()
    
    if api_key:
        # Save to .env file
        env_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), '.env')
        
        try:
            # Read existing .env content
            env_content = ""
            if os.path.exists(env_path):
                with open(env_path, 'r') as f:
                    env_content = f.read()
            
            # Remove old GEMINI_API_KEY if exists
            lines = env_content.split('\n')
            lines = [line for line in lines if not line.startswith('GEMINI_API_KEY=')]
            
            # Add new API key
            lines.append(f'GEMINI_API_KEY={api_key}')
            
            # Write back to .env
            with open(env_path, 'w') as f:
                f.write('\n'.join(lines))
            
            print(f"✓ API key saved to {env_path}")
            
            # Set environment variable for current session
            os.environ['GEMINI_API_KEY'] = api_key
            
        except Exception as e:
            print(f"✗ Error saving API key: {e}")
            print(f"Please manually set GEMINI_API_KEY environment variable to: {api_key}")
    else:
        print("⚠ Skipped API key configuration")
        print("To enable Gemini later, set GEMINI_API_KEY environment variable")
    
    print("\n" + "=" * 70)
    print("  SETUP COMPLETE")
    print("=" * 70)
    print("\n✓ Gemini AI integration is ready!")
    print("\nNext steps:")
    if api_key:
        print("  1. Restart the Flask server")
        print("  2. Upload an image to Detection.html")
        print("  3. See combined analysis from Model + Gemini AI")
    else:
        print("  1. Get API key from: https://makersuite.google.com/app/apikey")
        print("  2. Set GEMINI_API_KEY environment variable")
        print("  3. Restart the Flask server")
    print("=" * 70 + "\n")

if __name__ == "__main__":
    setup_gemini()
