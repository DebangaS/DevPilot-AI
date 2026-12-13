
import os
from collections.abc import Set as AbstractSet

from dotenv import load_dotenv
from google import genai
from google.genai import types

from app.agent.models import AgentRunResult, ToolObservation
from app.agent.redaction import redact_text, redact_value
from app.tools.outcomes import ToolExecutionOutcome, ToolOutcomeKind
from app.tools.registry import TOOL_DECLARATIONS, execute_tool_with_outcome

MAX_TOOL_CALL_ROUNDS = 10
TOOL_LIMIT_MESSAGE = "Tool call limit reached. Please try a narrower request."
TOOL_SECURITY_MESSAGE = "A tool request was blocked by workspace security policy."

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
model = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

if not api_key:
    raise RuntimeError("GEMINI_API_KEY not configured")

client = genai.Client(api_key=api_key)


def run_agent(
    prompt: str,
    *,
    authorized_overwrites: AbstractSet[str] = frozenset(),
    allowed_tool_names: AbstractSet[str] | None = None,
) -> AgentRunResult:
    """Run a bounded Gemini tool loop and retain tool execution evidence."""
    allowed_names = set(
        (
            declaration.name or "" for declaration in TOOL_DECLARATIONS
        )
        if allowed_tool_names is None
        else allowed_tool_names
    )
    declarations = [
        declaration
        for declaration in TOOL_DECLARATIONS
        if declaration.name in allowed_names
    ]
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
    observations: list[ToolObservation] = []

    for round_index in range(MAX_TOOL_CALL_ROUNDS + 1):
        response = client.models.generate_content(
            model=model,
            contents=list(contents),
            config=types.GenerateContentConfig(
                tools=[types.Tool(function_declarations=declarations)]
            ),
        )
        candidate = response.candidates[0] if response.candidates else None
        if candidate is None or candidate.content is None:
            return AgentRunResult(response.text or "No response generated.", observations)

        function_calls = [
            part.function_call
            for part in candidate.content.parts or []
            if part.function_call is not None
        ]
        if not function_calls:
            return AgentRunResult(response.text or "No response generated.", observations)

        if round_index >= MAX_TOOL_CALL_ROUNDS:
            return AgentRunResult(TOOL_LIMIT_MESSAGE, observations)

        contents.append(candidate.content)
        function_responses = []
        for call in function_calls:
            name = call.name or ""
            arguments = call.args or {}
            if name not in allowed_names:
                outcome = ToolExecutionOutcome(
                    ToolOutcomeKind.SECURITY_DENIED,
                    {"error": "Tool is not allowed in this operation."},
                )
            else:
                try:
                    outcome = execute_tool_with_outcome(
                        name,
                        arguments,
                        authorized_overwrites=authorized_overwrites,
                    )
                except Exception:  # noqa: BLE001 - do not propagate raw tool exceptions.
                    outcome = ToolExecutionOutcome(
                        ToolOutcomeKind.FAILED,
                        {"error": "Tool execution failed safely."},
                    )
            safe_result = redact_value(outcome.result)
            observations.append(
                ToolObservation(name, safe_result, outcome.kind, outcome.normalized_path)
            )
            if outcome.kind is ToolOutcomeKind.SECURITY_DENIED:
                return AgentRunResult(TOOL_SECURITY_MESSAGE, observations)
            response_args = {"result": safe_result}
            function_responses.append(
                types.Part.from_function_response(
                    name=name or "unknown",
                    response=response_args,
                    id=call.id,
                )
            )
        contents.append(types.Content(role="user", parts=function_responses))

    return AgentRunResult(TOOL_LIMIT_MESSAGE, observations)


def ask_agent(
    prompt: str,
    *,
    authorized_overwrites: AbstractSet[str] = frozenset(),
) -> str:
    """Backward-compatible string response interface."""
    return redact_text(
        run_agent(prompt, authorized_overwrites=authorized_overwrites).output
    )
