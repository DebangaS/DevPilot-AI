
import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

from app.tools.registry import TOOL_DECLARATIONS, execute_tool

MAX_TOOL_CALL_ROUNDS = 10
TOOL_LIMIT_MESSAGE = "Tool call limit reached. Please try a narrower request."

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
model = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

if not api_key:
    raise RuntimeError("GEMINI_API_KEY not configured")

client = genai.Client(api_key=api_key)


def ask_agent(prompt: str) -> str:
    contents: list[types.Content] = [
        types.Content(
            role="user",
            parts=[
                types.Part(
                    text=(
                        "You are DevPilot, an AI coding assistant. Help users write, "
                        "understand, debug and optimize code. Use the provided "
                        "filesystem tools when needed.\n\nUser request:\n"
                        f"{prompt}"
                    )
                )
            ],
        )
    ]

    for round_index in range(MAX_TOOL_CALL_ROUNDS + 1):
        response = client.models.generate_content(
            model=model,
            contents=list(contents),
            config=types.GenerateContentConfig(
                tools=[types.Tool(function_declarations=TOOL_DECLARATIONS)]
            ),
        )
        candidate = response.candidates[0] if response.candidates else None
        if candidate is None or candidate.content is None:
            return response.text or "No response generated."

        function_calls = [
            part.function_call
            for part in candidate.content.parts or []
            if part.function_call is not None
        ]
        if not function_calls:
            return response.text or "No response generated."

        if round_index >= MAX_TOOL_CALL_ROUNDS:
            return TOOL_LIMIT_MESSAGE

        contents.append(candidate.content)
        function_responses = []
        for call in function_calls:
            result = execute_tool(call.name or "", call.args or {})
            response_args = {"result": result}
            function_responses.append(
                types.Part.from_function_response(
                    name=call.name or "unknown",
                    response=response_args,
                    id=call.id,
                )
            )
        contents.append(types.Content(role="user", parts=function_responses))

    return TOOL_LIMIT_MESSAGE
