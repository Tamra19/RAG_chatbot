import os
from dotenv import load_dotenv
from google import genai

def main():
    load_dotenv()
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("API key not found.")
        return
        
    client = genai.Client(api_key=api_key)
    
    print("Available Models supporting generateContent:")
    try:
        models = client.models.list()
        for model in models:
            if 'generateContent' in model.supported_actions:
                print(f"- {model.name}")
    except Exception as e:
        print(f"Error fetching models: {e}")

if __name__ == "__main__":
    main()
