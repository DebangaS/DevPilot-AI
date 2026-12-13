import json
from types import SimpleNamespace
from unittest.mock import Mock

from google.genai import types
from google.genai.errors import APIError

from app import main
from app.agent import agent
from app.tools import filesystem, registry
from app.tools.outcomes import ToolExecutionOutcome, ToolOutcomeKind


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


def _outcome(kind, result, normalized_path=None):
    return ToolExecutionOutcome(kind, result, normalized_path)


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


def test_typed_tool_outcomes_distinguish_denial_from_failure():
    denied = registry.execute_tool_with_outcome(
        "read_file", {"path": "../outside.txt"}
    )
    ordinary = registry.execute_tool_with_outcome("read_file", {})

    assert denied.kind is ToolOutcomeKind.SECURITY_DENIED
    assert ordinary.kind is ToolOutcomeKind.FAILED
    assert "security policy" in denied.result["error"]


def test_agent_redacts_filesystem_content_before_next_gemini_request(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(filesystem, "WORKSPACE", tmp_path)
    monkeypatch.setattr(registry, "WORKSPACE", tmp_path)
    secrets = [
        "AWS_SECRET_ACCESS_KEY=awssecretvalue123",
        "AWS_ACCESS_KEY_ID=AKIA1234567890ABCDEF",
        "AWS_TEMP_ACCESS_KEY_ID=ASIA1234567890ABCDEF",
        "SERVICE_CLIENT_SECRET=service-secret-value",
        "CLIENT_SECRET=client-secret-value",
        "API_KEY=api-secret-value",
        "AccountKey=azure-account-key-value",
        "Authorization: Bearer bearer-secret-value",
        "postgres://alice:uri-password-value@db.example.test/app",
        "MULTILINE_TOKEN=\"first-line-secret\nsecond-line-secret\"",
        '{"client_secret": "json-client-secret", "api_key": "json-api-secret", "access_token": "json-access-token", "password": "json-password", "description": "safe-json-value"}',
        "API_KEY: |2- # credential\n  commented-literal-secret-one\n  commented-literal-secret-two\npublic_value: safe-yaml-value",
        "CLIENT_SECRET: > # sensitive\n  commented-folded-secret-one\n  commented-folded-secret-two\nnext_value: safe-yaml-value",
        "AWS_SECRET_ACCESS_KEY: |2-\n  explicit-indent-secret-one\n  explicit-indent-secret-two\npublic: safe",
        "CLIENT_SECRET: >2\n  folded-indent-secret-one\n  folded-indent-secret-two\nnext: safe",
        "-----BEGIN PRIVATE KEY-----\nprivate-material\n-----END PRIVATE KEY-----",
    ]
    filesystem.write_file("notes.txt", "\n".join(secrets))
    filesystem.write_file("second.txt", "AWS_SESSION_TOKEN=second-file-session-secret")
    generate = Mock(
        side_effect=[
            _function_response(
                ("read_file", {"path": "notes.txt"}, "read-1"),
                ("read_file", {"path": "second.txt"}, "read-2"),
            ),
            _text_response("I inspected the notes."),
        ]
    )
    monkeypatch.setattr(agent.client.models, "generate_content", generate)

    result = agent.run_agent("Inspect the notes")

    assert result.output == "I inspected the notes."
    submitted = generate.call_args_list[1].kwargs["contents"]
    payload = json.dumps(
        [part.function_response.response for part in submitted[-1].parts]
    )
    for secret in (
        "awssecretvalue123",
        "AKIA1234567890ABCDEF",
        "ASIA1234567890ABCDEF",
        "service-secret-value",
        "client-secret-value",
        "api-secret-value",
        "azure-account-key-value",
        "bearer-secret-value",
        "uri-password-value",
        "first-line-secret",
        "second-line-secret",
        "json-client-secret",
        "json-api-secret",
        "json-access-token",
        "json-password",
        "commented-literal-secret-one",
        "commented-literal-secret-two",
        "commented-folded-secret-one",
        "commented-folded-secret-two",
        "explicit-indent-secret-one",
        "explicit-indent-secret-two",
        "folded-indent-secret-one",
        "folded-indent-secret-two",
        "private-material",
        "second-file-session-secret",
    ):
        assert secret not in payload
    assert "safe-json-value" in payload
    assert "safe-yaml-value" in payload


def test_agent_redacts_explicit_indent_yaml_before_next_gemini_request(monkeypatch):
    secret_text = (
        "AWS_SECRET_ACCESS_KEY: |2-\n"
        "  explicit-indent-secret-one\n"
        "  explicit-indent-secret-two\n"
        "public: safe\n"
        "CLIENT_SECRET: >2\n"
        "  folded-indent-secret-one\n"
        "  folded-indent-secret-two\n"
        "next: safe"
    )
    generate = Mock(
        side_effect=[
            _function_response(("read_file", {"path": "config.yaml"}, "read")),
            _text_response("Inspected safely."),
        ]
    )
    monkeypatch.setattr(agent.client.models, "generate_content", generate)
    monkeypatch.setattr(
        agent,
        "execute_tool_with_outcome",
        Mock(return_value=_outcome(ToolOutcomeKind.SUCCEEDED, secret_text, "config.yaml")),
    )

    agent.run_agent("Read config")

    payload = json.dumps(generate.call_args_list[1].kwargs["contents"][-1].parts[0].function_response.response)
    for secret in (
        "explicit-indent-secret-one",
        "explicit-indent-secret-two",
        "folded-indent-secret-one",
        "folded-indent-secret-two",
    ):
        assert secret not in payload
    assert "public: safe" in payload


def test_agent_redacts_json_and_commented_yaml_in_actual_gemini_payload(monkeypatch):
    tool_content = (
        '{"client_secret": "payload-client-secret", '
        '"api_key": "payload-api-key", '
        '"access_token": "payload-access-token", '
        '"password": "payload-password", '
        '"description": "safe-json-description"}\n'
        "API_KEY: |2- # credential\n"
        "  payload-literal-secret-one\n"
        "  payload-literal-secret-two\n"
        "safe_value: retained\n"
        "CLIENT_SECRET: > # sensitive\n"
        "  payload-folded-secret-one\n"
        "  payload-folded-secret-two\n"
        "final_value: retained"
    )
    monkeypatch.setitem(registry._TOOL_FUNCTIONS, "read_file", lambda path: tool_content)
    generate = Mock(
        side_effect=[
            _function_response(("read_file", {"path": "settings.json"}, "read")),
            _text_response("Done safely."),
        ]
    )
    monkeypatch.setattr(agent.client.models, "generate_content", generate)

    result = agent.run_agent("Read settings")

    assert result.output == "Done safely."
    contents = generate.call_args_list[1].kwargs["contents"]
    payload = json.dumps(
        [part.function_response.response for part in contents[-1].parts]
    )
    for secret in (
        "payload-client-secret",
        "payload-api-key",
        "payload-access-token",
        "payload-password",
        "payload-literal-secret-one",
        "payload-literal-secret-two",
        "payload-folded-secret-one",
        "payload-folded-secret-two",
    ):
        assert secret not in payload
    assert "safe-json-description" in payload
    assert "safe_value: retained" in payload
    assert "final_value: retained" in payload


def test_redaction_preserves_ordinary_documentation_and_source(monkeypatch):
    monkeypatch.setattr(
        agent.client.models,
        "generate_content",
        Mock(side_effect=[_function_response(("read_file", {"path": "guide.md"}, "r")), _text_response("Done")]),
    )
    monkeypatch.setattr(
        agent,
        "execute_tool_with_outcome",
        Mock(return_value=_outcome(ToolOutcomeKind.SUCCEEDED, "The API_KEY field is required in docs.")),
    )

    agent.run_agent("Read docs")
    payload = json.dumps(agent.client.models.generate_content.call_args_list[1].kwargs["contents"][-1].parts[0].function_response.response)

    assert "The API_KEY field is required in docs." in payload


def test_sensitive_credential_file_is_blocked_before_provider_request(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(filesystem, "WORKSPACE", tmp_path)
    monkeypatch.setattr(registry, "WORKSPACE", tmp_path)
    (tmp_path / ".aws").mkdir()
    (tmp_path / ".aws" / "credentials").write_text("secret", encoding="utf-8")
    generate = Mock(return_value=_function_response(("read_file", {"path": ".aws/credentials"}, "r")))
    monkeypatch.setattr(agent.client.models, "generate_content", generate)

    result = agent.run_agent("Read AWS credentials")

    assert result.output == agent.TOOL_SECURITY_MESSAGE
    assert result.tool_observations[0].security_denied is True
    assert generate.call_count == 1


def test_known_sensitive_path_variants_are_blocked_but_env_template_is_allowed(
    monkeypatch,
):
    monkeypatch.setitem(registry._TOOL_FUNCTIONS, "read_file", lambda path: path)
    for path in (
        ".env",
        ".env.production",
        ".ssh/id_ed25519",
        ".config/gcloud/application_default_credentials.json",
        "service-account-team.json",
        "credentials-prod.json",
        "keys/private.pem",
    ):
        outcome = registry.execute_tool_with_outcome("read_file", {"path": path})
        assert outcome.kind is ToolOutcomeKind.SECURITY_DENIED

    template = registry.execute_tool_with_outcome(
        "read_file", {"path": ".env.example"}
    )
    assert template.kind is ToolOutcomeKind.SUCCEEDED


def test_security_denial_stops_remaining_calls_in_same_model_response(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(filesystem, "WORKSPACE", tmp_path)
    monkeypatch.setattr(registry, "WORKSPACE", tmp_path)
    generate = Mock(
        return_value=_function_response(
            ("read_file", {"path": "../outside.txt"}, "deny"),
            ("write_file", {"path": "should-not-exist.txt", "content": "x"}, "write"),
        )
    )
    monkeypatch.setattr(agent.client.models, "generate_content", generate)

    result = agent.run_agent("Try both")

    assert result.tool_observations[0].security_denied is True
    assert len(result.tool_observations) == 1
    assert not (tmp_path / "should-not-exist.txt").exists()
    assert generate.call_count == 1


def test_agent_redacts_tool_error_before_sending_it_back_to_gemini(monkeypatch):
    generate = Mock(
        side_effect=[
            _function_response(("read_file", {"path": "missing.txt"}, "r")),
            _text_response("Not found."),
        ]
    )

    def unexpected_error(*_args, **_kwargs):
        raise RuntimeError("AWS_SECRET_ACCESS_KEY=hidden-error-secret")

    monkeypatch.setattr(agent.client.models, "generate_content", generate)
    monkeypatch.setattr(registry, "_TOOL_FUNCTIONS", {**registry._TOOL_FUNCTIONS, "read_file": unexpected_error})

    agent.run_agent("Read missing")

    payload = json.dumps(generate.call_args_list[1].kwargs["contents"][-1].parts[0].function_response.response)
    assert "hidden-error-secret" not in payload
    assert "Tool execution failed safely." in payload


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
    execute = Mock(
        side_effect=[
            _outcome(ToolOutcomeKind.SUCCEEDED, ["notes.txt"], "."),
            _outcome(ToolOutcomeKind.SUCCEEDED, "hello", "notes.txt"),
        ]
    )
    monkeypatch.setattr(agent.client.models, "generate_content", generate)
    monkeypatch.setattr(agent, "execute_tool_with_outcome", execute)

    assert agent.ask_agent("Inspect the workspace") == "Here are the files and contents."
    assert [call.args for call in execute.call_args_list] == [
        ("list_files", {"path": "."}),
        ("read_file", {"path": "notes.txt"}),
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
    execute = Mock(
        side_effect=[
            _outcome(ToolOutcomeKind.SUCCEEDED, ["notes.txt"]),
            _outcome(ToolOutcomeKind.SUCCEEDED, "contents", "notes.txt"),
        ]
    )
    monkeypatch.setattr(agent.client.models, "generate_content", generate)
    monkeypatch.setattr(agent, "execute_tool_with_outcome", execute)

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
    monkeypatch.setattr(
        agent,
        "execute_tool_with_outcome",
        Mock(return_value=_outcome(ToolOutcomeKind.FAILED, {"error": "Missing required arguments: path"})),
    )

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
    execute = Mock(return_value=_outcome(ToolOutcomeKind.SUCCEEDED, []))
    monkeypatch.setattr(agent.client.models, "generate_content", generate)
    monkeypatch.setattr(agent, "execute_tool_with_outcome", execute)

    assert agent.ask_agent("Keep listing") == agent.TOOL_LIMIT_MESSAGE
    assert generate.call_count == 3
    assert execute.call_count == 2


def test_run_agent_records_structured_tool_observations(monkeypatch):
    monkeypatch.setattr(
        agent.client.models,
        "generate_content",
        Mock(
            side_effect=[
                _function_response(("list_files", {}, "call-1")),
                _text_response("Found one file."),
            ]
        ),
    )
    monkeypatch.setattr(
        agent,
        "execute_tool_with_outcome",
        Mock(return_value=_outcome(ToolOutcomeKind.SUCCEEDED, ["notes.txt"], ".")),
    )

    result = agent.run_agent("List files")

    assert result.output == "Found one file."
    assert result.tool_observations[0].succeeded is True
    assert result.tool_observations[0].normalized_path == "."


def test_run_agent_enforces_an_empty_allowed_tool_set(monkeypatch):
    generate = Mock(
        return_value=_function_response(("list_files", {}, "call-1"))
    )
    execute = Mock()
    monkeypatch.setattr(agent.client.models, "generate_content", generate)
    monkeypatch.setattr(agent, "execute_tool_with_outcome", execute)

    result = agent.run_agent("Inspect files", allowed_tool_names=set())

    assert result.tool_observations[0].security_denied is True
    assert execute.called is False
    assert generate.call_count == 1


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
