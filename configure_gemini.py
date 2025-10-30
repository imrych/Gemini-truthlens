"""
Quick Gemini API Key Configuration
"""
import os

print("\n" + "=" * 70)
print("  GEMINI AI - API KEY SETUP")
print("=" * 70)

print("\n📝 How to get your Gemini API key:")
print("  1. Visit: https://makersuite.google.com/app/apikey")
print("  2. Sign in with your Google account")
print("  3. Click 'Create API Key'")
print("  4. Copy the API key")

print("\n" + "-" * 70)
api_key = input("\nEnter your Gemini API key: ").strip()

if api_key:
    # Save to .env file in backend directory
    env_path = os.path.join(os.path.dirname(__file__), 'backend', '.env')
    
    try:
        with open(env_path, 'w') as f:
            f.write(f"GEMINI_API_KEY={api_key}\n")
        
        print("\n✓ API key saved successfully!")
        print(f"✓ Location: {env_path}")
        print("\n✓ Gemini AI is now configured!")
        print("\nNext step: Start the server with:")
        print("  python backend/app.py")
    except Exception as e:
        print(f"\n✗ Error saving API key: {e}")
        print("\nManual setup:")
        print(f"  1. Create file: backend\\.env")
        print(f"  2. Add line: GEMINI_API_KEY={api_key}")
else:
    print("\n⚠ No API key entered. Gemini AI will not work.")
    print("\nYou can configure it later by:")
    print("  1. Creating backend\\.env file")
    print("  2. Adding: GEMINI_API_KEY=your_key_here")

print("\n" + "=" * 70 + "\n")
