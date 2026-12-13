import json
from unittest.mock import Mock

from app import main
from app.agent import execution
from app.agent.models import (
    AgentRunResult,
    ExpectedOutput,
    TaskState,
    TaskStatus,
    ToolObservation,
)
from app.agent.redaction import redact_text
from app.tools import filesystem
from app.tools.filesystem import write_file
from app.tools.outcomes import ToolOutcomeKind


def test_redact_text_covers_common_credentials():
    secrets = [
        "AWS_SECRET_ACCESS_KEY=aws-secret-value",
        "AWS_ACCESS_KEY_ID=AKIA1234567890ABCDEF",
        "AWS_TEMP_ACCESS_KEY_ID=ASIA1234567890ABCDEF",
        "SERVICE_CLIENT_SECRET=service-secret-value",
        "CLIENT_SECRET=client-secret-value",
        "API_KEY=api-key-value",
        "AccountKey=azure-key-value",
        "Authorization: Bearer bearer-value",
        "postgres://alice:uri-password@db.example.test/database",
        'MULTILINE_TOKEN="line-one-secret\nline-two-secret"',
        "AWS_SECRET_ACCESS_KEY: |\n  yaml-line-one\n  yaml-line-two\nnext: safe",
        "AWS_SECRET_ACCESS_KEY: |2-\n  explicit-indent-line-one\n  explicit-indent-line-two\nnext: safe",
        "CLIENT_SECRET: >2\n  folded-secret-line-one\n  folded-secret-line-two\npublic: visible",
        "API_KEY: |-2\n  reversed-indicator-secret\nother: safe",
        "-----BEGIN PRIVATE KEY-----\nprivate-key-material\n-----END PRIVATE KEY-----",
        "-----BEGIN RSA PRIVATE KEY-----\nmore-private-material\n-----END RSA PRIVATE KEY-----",
        "AIzaSyA123456789012345678901234567890123",
        "eyJabcdefghijk.abcdefghijk.abcdefghijk",
        "password=hunter2",
        "xoxb-01234567890123456789",
        "ghp_abcdefghijklmnopqrstuvwxyz012345",
        "sk-proj-abcdefghijklmnopqrstuvwxyz012345",
    ]
    text = "\n".join(secrets)

    redacted = redact_text(text)

    for secret in (
        "aws-secret-value",
        "AKIA1234567890ABCDEF",
        "ASIA1234567890ABCDEF",
        "service-secret-value",
        "client-secret-value",
        "api-key-value",
        "azure-key-value",
        "bearer-value",
        "uri-password",
        "line-one-secret",
        "line-two-secret",
        "yaml-line-one",
        "yaml-line-two",
        "explicit-indent-line-one",
        "explicit-indent-line-two",
        "folded-secret-line-one",
        "folded-secret-line-two",
        "reversed-indicator-secret",
        "private-key-material",
        "more-private-material",
        "AIzaSyA123456789012345678901234567890123",
        "eyJabcdefghijk.abcdefghijk.abcdefghijk",
        "hunter2",
        "xoxb-01234567890123456789",
        "ghp_abcdefghijklmnopqrstuvwxyz012345",
        "sk-proj-abcdefghijklmnopqrstuvwxyz012345",
    ):
        assert secret not in redacted


def test_redaction_does_not_change_unassigned_documentation():
    text = "The API_KEY field names the configuration option in this documentation."
    assert redact_text(text) == text


def test_redacts_quoted_json_secret_keys_without_redacting_safe_fields():
    text = (
        '{"client_secret": "json-client-secret", '
        '"api_key": "json-api-secret", '
        '"access_token": "json-access-token", '
        '"password": "json-password", '
        '"description": "ordinary text"}'
    )

    redacted = redact_text(text)

    for secret in (
        "json-client-secret",
        "json-api-secret",
        "json-access-token",
        "json-password",
    ):
        assert secret not in redacted
    assert '"description": "ordinary text"' in redacted


def test_redacts_commented_yaml_literal_and_folded_blocks_completely():
    text = (
        "API_KEY: |2- # credential\n"
        "  literal-first-secret-line\n"
        "  literal-second-secret-line\n"
        "public_value: retained\n"
        "CLIENT_SECRET: > # sensitive\n"
        "  folded-first-secret-line\n"
        "  folded-second-secret-line\n"
        "description: retained too"
    )

    redacted = redact_text(text)

    for secret in (
        "literal-first-secret-line",
        "literal-second-secret-line",
        "folded-first-secret-line",
        "folded-second-secret-line",
    ):
        assert secret not in redacted
    assert "public_value: retained" in redacted
    assert "description: retained too" in redacted


def test_workspace_credentials_are_not_returned_in_autonomous_report(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(filesystem, "WORKSPACE", tmp_path)
    monkeypatch.setattr(
        main.task_history, "HISTORY_DB_PATH", tmp_path / "history.sqlite3"
    )
    credential = "AIzaSyB123456789012345678901234567890123"
    file_content = f"Status: complete\nGEMINI_API_KEY={credential}\npassword=hunter2"
    write_file("report.txt", file_content)
    task = TaskState(
        "report",
        "Create report",
        expected_outputs=[ExpectedOutput("report.txt", ["Status: complete"])],
    )
    monkeypatch.setattr(
        execution,
        "run_agent",
        Mock(
            return_value=AgentRunResult(
                f"Saved {credential}; Bearer abcdef1234567890",
                [
                    ToolObservation(
                        "write_file",
                        "File saved: report.txt",
                        ToolOutcomeKind.SUCCEEDED,
                        "report.txt",
                    )
                ],
            )
        ),
    )

    report = execution.execute_plan("Create report", [task], authorized_overwrites=set())
    task_result = report.tasks[0]
    monkeypatch.setattr(main, "run_autonomous", Mock(return_value=report))

    response = main.autonomous(main.AutonomousRequest(objective="Create report"))
    response_json = json.dumps(response)

    assert task_result.status is TaskStatus.UNVERIFIED
    assert credential not in task_result.output
    assert "abcdef1234567890" not in task_result.output
    assert credential not in task_result.verification_evidence
    assert "hunter2" not in task_result.verification_evidence
    assert credential not in response_json
    assert "hunter2" not in response_json
