"""Filename-based protection for well-known credential stores.

This list is only one layer: file contents are still redacted before they are
sent to Gemini, because credentials can live in arbitrarily named files.
"""

from pathlib import PurePosixPath

_SENSITIVE_NAMES = {
    ".env",
    ".envrc",
    ".netrc",
    ".npmrc",
    ".pypirc",
    ".git-credentials",
    "credentials",
    "credentials.json",
    "application_default_credentials.json",
    "id_rsa",
    "id_ed25519",
    "id_ecdsa",
    "id_dsa",
    "service-account.json",
    "service_account.json",
}
_SENSITIVE_DIRECTORIES = {
    ".aws",
    ".azure",
    ".ssh",
    ".gnupg",
    ".docker",
    ".kube",
}
_SENSITIVE_SUFFIXES = {".pem", ".key", ".p12", ".pfx", ".ppk", ".jks"}
_SAFE_ENV_TEMPLATES = {".env.example", ".env.sample", ".env.template"}


def is_sensitive_path(normalized_path: str) -> bool:
    """Return whether a known credential-bearing path should not be read."""
    path = PurePosixPath(normalized_path.lower())
    parts = path.parts
    basename = path.name
    if any(part in _SENSITIVE_DIRECTORIES for part in parts):
        return True
    if basename in _SAFE_ENV_TEMPLATES:
        return False
    if basename in _SENSITIVE_NAMES or basename.endswith(".env"):
        return True
    if basename.startswith(
        (
            "credentials.",
            "credentials-",
            "credentials_",
            "service-account",
            "service_account",
        )
    ):
        return True
    if basename.startswith(".env."):
        return True
    if any(basename.endswith(suffix) for suffix in _SENSITIVE_SUFFIXES):
        return True
    return any(
        parts[index : index + 2] == (".config", "gcloud")
        for index in range(len(parts) - 1)
    )
