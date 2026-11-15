
import os
from dotenv import load_dotenv
from sarvamai import SarvamAI

load_dotenv()

api_key = os.getenv("SARVAM_API_KEY")

if not api_key:
    print("API key not found. Check the backend .env file.")
else:
    try:
        client = SarvamAI(api_subscription_key=api_key)

        response = client.text.translate(
            input="Hello, how are you?",
            source_language_code="en-IN",
            target_language_code="hi-IN",
        )

        print("Sarvam API connection successful!")
        print("Translation:", response)

    except Exception as e:
        print("Sarvam API test failed.")
        print(type(e).__name__, str(e))
