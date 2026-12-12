from types import SimpleNamespace
from unittest.mock import Mock

from google.genai import types
from google.genai.errors import APIError

from app import main
from app.agent import agent
from app.tools import registry


def _function_response(*calls: tuple[str, dict[str, str], str]):
    parts = [
        types.Part(
            function_call=types.FunctionCall(name=name, args=arguments, id=call_id)
        )
        for name, arguments, call_id in calls
    ]
    return SimpleNamespace(
        text=None,
        candidates=[SimpleNamespace(content=types.Content(role="model", parts=parts))],
    )


def _text_response(text: str):
    return SimpleNamespace(text=text, candidates=[])


def test_execute_tool_success_and_validation(monkeypatch):
    monkeypatch.setitem(registry._TOOL_FUNCTIONS, "list_files", lambda path=".": [path])

    assert registry.execute_tool("list_files", {"path": "src"}) == ["src"]
    assert registry.execute_tool("list_files", {"invalid": "x"}) == {
        "error": "Unexpected arguments: invalid"
    }
    assert registry.execute_tool("read_file", {}) == {
        "error": "Missing required arguments: path"
    }
    assert registry.execute_tool("read_file", {"path": 42}) == {
        "error": "Tool arguments must have string values."
    }
    assert registry.execute_tool("read_file", []) == {
        "error": "Tool arguments must be an object."
    }


def test_execute_tool_unknown_and_execution_error(monkeypatch):
    assert registry.execute_tool("not_a_tool", {}) == {
        "error": "Unknown tool: not_a_tool"
    }

    def fail_read(path: str) -> str:
        del path
        raise ValueError("File not found")

    monkeypatch.setitem(registry._TOOL_FUNCTIONS, "read_file", fail_read)
    assert registry.execute_tool("read_file", {"path": "missing.txt"}) == {
        "error": "File not found"
    }


def test_ask_agent_executes_multiple_calls_in_one_response(monkeypatch):
    generate = Mock(
        side_effect=[
            _function_response(
                ("list_files", {"path": "."}, "call-1"),
                ("read_file", {"path": "notes.txt"}, "call-2"),
            ),
            _text_response("Here are the files and contents."),
        ]
    )
    monkeypatch.setattr(agent.client.models, "generate_content", generate)
    monkeypatch.setattr(agent, "execute_tool", Mock(side_effect=[["notes.txt"], "hello"]))

    assert agent.ask_agent("Inspect the workspace") == "Here are the files and contents."
    assert agent.execute_tool.call_args_list == [
        (("list_files", {"path": "."}),),
        (("read_file", {"path": "notes.txt"}),),
    ]
    submitted = generate.call_args_list[1].kwargs["contents"]
    assert submitted[-1].role == "user"
    assert [part.function_response.id for part in submitted[-1].parts] == [
        "call-1",
        "call-2",
    ]


def test_ask_agent_continues_consecutive_tool_rounds(monkeypatch):
    generate = Mock(
        side_effect=[
            _function_response(("list_files", {}, "call-1")),
            _function_response(("read_file", {"path": "notes.txt"}, "call-2")),
            _text_response("Done."),
        ]
    )
    execute = Mock(side_effect=[["notes.txt"], "contents"])
    monkeypatch.setattr(agent.client.models, "generate_content", generate)
    monkeypatch.setattr(agent, "execute_tool", execute)

    assert agent.ask_agent("Read the notes") == "Done."
    assert generate.call_count == 3
    assert execute.call_count == 2
    second_request_contents = generate.call_args_list[1].kwargs["contents"]
    assert second_request_contents[-1].parts[0].function_response.response == {
        "result": ["notes.txt"]
    }


def test_ask_agent_returns_tool_errors_to_gemini(monkeypatch):
    generate = Mock(
        side_effect=[
            _function_response(("read_file", {}, "call-1")),
            _text_response("The path argument was missing."),
        ]
    )
    monkeypatch.setattr(agent.client.models, "generate_content", generate)
    monkeypatch.setattr(agent, "execute_tool", registry.execute_tool)

    assert agent.ask_agent("Read a file") == "The path argument was missing."
    response_part = generate.call_args_list[1].kwargs["contents"][-1].parts[0]
    assert response_part.function_response.response == {
        "result": {"error": "Missing required arguments: path"}
    }


def test_ask_agent_stops_at_tool_call_round_limit(monkeypatch):
    monkeypatch.setattr(agent, "MAX_TOOL_CALL_ROUNDS", 2)
    generate = Mock(
        side_effect=[
            _function_response(("list_files", {}, "call-1")),
            _function_response(("list_files", {}, "call-2")),
            _function_response(("list_files", {}, "call-3")),
        ]
    )
    execute = Mock(return_value=[])
    monkeypatch.setattr(agent.client.models, "generate_content", generate)
    monkeypatch.setattr(agent, "execute_tool", execute)

    assert agent.ask_agent("Keep listing") == agent.TOOL_LIMIT_MESSAGE
    assert generate.call_count == 3
    assert execute.call_count == 2


def test_chat_returns_generic_error_for_gemini_api_failure(monkeypatch):
    monkeypatch.setattr(
        main,
        "ask_agent",
        Mock(side_effect=APIError(500, {"message": "sensitive provider details"})),
    )

    try:
        main.chat(main.ChatRequest(message="Hello"))
    except main.HTTPException as error:
        assert error.status_code == 500
        assert error.detail == "AI request failed. Check server logs."
        assert "sensitive" not in error.detail
    else:
        raise AssertionError("Expected an HTTPException for a Gemini API failure")
