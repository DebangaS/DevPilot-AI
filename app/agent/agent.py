
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
model = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

if not api_key:
    raise RuntimeError("GEMINI_API_KEY not configured")

client = genai.Client(api_key=api_key)


def ask_agent(prompt: str) -> str:
    response = client.models.generate_content(
        model=model,
        contents=f"""
        You are DevPilot, an AI coding assistant.
        Help users write, understand, debug and optimize code.
        
        User request:
        {prompt}
        """
    )
    return response.text or "No response generated."
