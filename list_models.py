"""
List available Gemini models
"""
import google.generativeai as genai
import os

# Load API key
env_file = os.path.join(os.path.dirname(__file__), 'backend', '.env')
if os.path.exists(env_file):
    with open(env_file, 'r') as f:
        for line in f:
            if line.startswith('GEMINI_API_KEY='):
                api_key = line.split('=', 1)[1].strip().strip('"').strip("'")
                break

genai.configure(api_key=api_key)

print("\n=== Available Gemini Models ===\n")
for model in genai.list_models():
    if 'generateContent' in model.supported_generation_methods:
        print(f"✓ {model.name}")
        print(f"  Description: {model.description}")
        print(f"  Methods: {', '.join(model.supported_generation_methods)}")
        print()
