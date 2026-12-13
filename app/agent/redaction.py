"""Best-effort redaction for data sent to Gemini or returned to callers.

Pattern-based detection is defense in depth, not a guarantee. Unlabelled,
unknown, encoded, or novel credentials can remain undetected; sensitive-file
blocking and least-privilege workspace contents are still necessary.
"""

import re
from typing import Any

_PRIVATE_KEY = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
    re.IGNORECASE | re.DOTALL,
)
_BEARER = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]+=*")
_BASIC = re.compile(r"(?i)\bBasic\s+[A-Za-z0-9+/]{8,}={0,2}")
_SECRET_LABEL = (
    r"api[_-]?key|client[_-]?secret|secret(?:[_-]?access[_-]?key)?|"
    r"aws[_-]?secret[_-]?access[_-]?key|password|passwd|"
    r"access[_-]?token|refresh[_-]?token|id[_-]?token|session[_-]?token|token|"
    r"access[_-]?key(?:[_-]?id)?|private[_-]?key|credential|authorization|"
    r"account[_-]?key"
)
_YAML_BLOCK_SECRET = re.compile(
    rf"(?im)(?P<label>(?<![A-Za-z0-9])(?:{_SECRET_LABEL})"
    r"[ \t]*:[ \t]*[|>]"
    # YAML permits a chomping indicator and an indentation indicator in either
    # order, e.g. |2-, |-2, >4+, and >-.
    r"(?:[1-9][+-]?|[+-]?[1-9]|[+-])?"
    r"(?:[ \t]+\#[^\r\n]*)?[ \t]*\r?\n)"
    # Consume every indented scalar line (including blank lines), stopping at
    # the next non-indented YAML field so no part of the credential is kept.
    r"(?P<value>(?:(?:[ \t]+[^\r\n]*|[ \t]*(?=\r?\n|$))"
    r"(?:\r?\n|$))+)"
)
_SECRET_ASSIGNMENT = re.compile(
    rf"(?i)(?<![A-Za-z0-9])(?P<name>(?:\"(?:{_SECRET_LABEL})\"|"
    rf"'(?:{_SECRET_LABEL})'|(?:{_SECRET_LABEL})))"
    r"(?P<separator>\s*[:=]\s*)"
    r"(?P<value>\"(?:\\.|[^\"])*\"|'(?:\\.|[^'])*'|[^\s,;]+)"
)
_URI_CREDENTIALS = re.compile(
    r"(?i)(?P<scheme>[a-z][a-z0-9+.-]*://)"
    r"(?P<user>[^/@:\s]+):(?P<password>[^/@\s]+)@"
)
_JWT = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")
_PROVIDER_KEYS = (
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    re.compile(r"\bsk-(?:ant-)?[A-Za-z0-9_-]{20,}\b"),
)


def redact_text(text: str) -> str:
    """Redact common labelled and provider credential formats."""
    redacted = _PRIVATE_KEY.sub("[REDACTED PRIVATE KEY]", text)
    redacted = _BEARER.sub("Bearer [REDACTED]", redacted)
    redacted = _BASIC.sub("Basic [REDACTED]", redacted)
    redacted = _YAML_BLOCK_SECRET.sub(
        lambda match: f"{match.group('label')}[REDACTED]\n", redacted
    )
    redacted = _SECRET_ASSIGNMENT.sub(
        lambda match: f"{match.group('name')}{match.group('separator')}[REDACTED]",
        redacted,
    )
    redacted = _URI_CREDENTIALS.sub(
        lambda match: f"{match.group('scheme')}[REDACTED]@",
        redacted,
    )
    redacted = _JWT.sub("[REDACTED JWT]", redacted)
    for pattern in _PROVIDER_KEYS:
        redacted = pattern.sub("[REDACTED CREDENTIAL]", redacted)
    return redacted


def redact_value(value: Any) -> Any:
    """Recursively redact strings in a JSON-compatible value."""
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, list):
        return [redact_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_value(item) for item in value)
    if isinstance(value, dict):
        return {key: redact_value(item) for key, item in value.items()}
    return value
