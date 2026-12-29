from __future__ import annotations

import hashlib
import os
import re
import stat
import tempfile
import unicodedata
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Callable, Iterator, Mapping

DEFAULT_ENV_PATH = Path(__file__).resolve().parent / ".env"
MAX_ENV_FILE_BYTES = 1_000_000
SESSION_OVERRIDES_STATE_KEY = "_model_api_session_overrides"
SAVE_ENV_CHECKBOX_KEY = "model_api_save_to_env"
ALLOWED_ENV_NAMES = frozenset({
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GOOGLE_API_KEY",
    "LOCAL_LLM_BASE_URL",
})
API_KEY_ENV_NAMES = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GOOGLE_API_KEY",
)
_ENV_ASSIGNMENT = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=")
_SESSION_OVERRIDES: ContextVar[Mapping[str, str]] = ContextVar(
    "model_api_session_overrides",
    default={},
)


class CredentialStoreError(ValueError):
    """A credential value or local .env file cannot be safely used."""


def _contains_disallowed_control(value: str) -> bool:
    return any(
        unicodedata.category(character) in {"Cc", "Zl", "Zp"}
        for character in value
    )


def validate_credential_values(
    values: Mapping[str, str],
    *,
    local_url_validator: Callable[[str], str],
) -> dict[str, str]:
    if not isinstance(values, Mapping):
        raise CredentialStoreError("Les paramètres de connexion doivent être un objet.")
    if set(values) - ALLOWED_ENV_NAMES:
        raise CredentialStoreError("Nom de variable non autorisé.")

    validated: dict[str, str] = {}
    for name, value in values.items():
        if not isinstance(value, str):
            raise CredentialStoreError("Une valeur de connexion doit être textuelle.")
        if _contains_disallowed_control(value):
            raise CredentialStoreError("Caractère de contrôle interdit dans une valeur.")
        normalized = value.strip()
        if not normalized:
            continue
        if name == "LOCAL_LLM_BASE_URL":
            try:
                normalized = local_url_validator(normalized)
            except ValueError:
                raise CredentialStoreError(
                    "Endpoint local invalide : utilisez une URL HTTP(S) de boucle locale en /v1."
                ) from None
        validated[name] = normalized
    return validated


def set_session_overrides(
    values: Mapping[str, str],
    *,
    local_url_validator: Callable[[str], str],
) -> None:
    validated = validate_credential_values(
        values,
        local_url_validator=local_url_validator,
    )
    _SESSION_OVERRIDES.set(validated)


@contextmanager
def session_override_context(
    values: Mapping[str, str],
    *,
    local_url_validator: Callable[[str], str],
) -> Iterator[None]:
    token = _SESSION_OVERRIDES.set(validate_credential_values(
        values,
        local_url_validator=local_url_validator,
    ))
    try:
        yield
    finally:
        _SESSION_OVERRIDES.reset(token)


def get_session_override(name: str) -> str | None:
    if name not in ALLOWED_ENV_NAMES:
        return None
    return _SESSION_OVERRIDES.get().get(name)


def get_session_override_values() -> Mapping[str, str]:
    return _SESSION_OVERRIDES.get()


def session_override_fingerprint(names: tuple[str, ...]) -> str:
    values = _SESSION_OVERRIDES.get()
    hashed_values = "\0".join(
        f"{name}={hashlib.sha256(values[name].encode('utf-8')).hexdigest()}"
        for name in sorted(set(names))
        if values.get(name)
    )
    return hashlib.sha256(hashed_values.encode("utf-8")).hexdigest()


def write_env_values(
    values: Mapping[str, str],
    *,
    path: Path = DEFAULT_ENV_PATH,
    local_url_validator: Callable[[str], str],
) -> None:
    validated = validate_credential_values(
        values,
        local_url_validator=local_url_validator,
    )
    if not validated:
        return

    existing = _read_env_lines(path)
    remaining = _remove_managed_lines(existing, set(validated))
    if remaining and not remaining[-1].endswith(("\n", "\r")):
        remaining[-1] += "\n"
    appended = [
        f'{name}="{_quote_env_value(validated[name])}"\n'
        for name in sorted(validated)
    ]
    contents = "".join([*remaining, *appended]).encode("utf-8")
    if len(contents) > MAX_ENV_FILE_BYTES:
        raise CredentialStoreError("Le fichier .env dépasse la taille autorisée.")
    _atomic_write_env(path, contents)


def remove_env_values(
    *,
    path: Path = DEFAULT_ENV_PATH,
    names: tuple[str, ...] = tuple(sorted(ALLOWED_ENV_NAMES)),
) -> bool:
    if set(names) - ALLOWED_ENV_NAMES:
        raise CredentialStoreError("Nom de variable non autorisé.")
    existing = _read_env_lines(path, missing_ok=True)
    remaining = _remove_managed_lines(existing, set(names))
    if remaining == existing:
        return False
    _atomic_write_env(path, "".join(remaining).encode("utf-8"))
    return True


def _read_env_lines(path: Path, *, missing_ok: bool = False) -> list[str]:
    try:
        file_stat = path.lstat()
    except FileNotFoundError:
        if missing_ok:
            return []
        return []
    except OSError:
        raise CredentialStoreError("Lecture du fichier .env impossible.") from None

    if not stat.S_ISREG(file_stat.st_mode):
        raise CredentialStoreError(
            "Le fichier .env doit être un fichier régulier, pas un lien symbolique."
        )
    if file_stat.st_size > MAX_ENV_FILE_BYTES:
        raise CredentialStoreError("Le fichier .env dépasse la taille autorisée.")

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
        with os.fdopen(descriptor, "rb") as source:
            if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
                raise CredentialStoreError(
                    "Le fichier .env doit être un fichier régulier, pas un lien symbolique."
                )
            contents = source.read(MAX_ENV_FILE_BYTES + 1)
    except FileNotFoundError:
        if missing_ok:
            return []
        return []
    except CredentialStoreError:
        raise
    except OSError:
        raise CredentialStoreError("Lecture du fichier .env impossible.") from None
    if len(contents) > MAX_ENV_FILE_BYTES:
        raise CredentialStoreError("Le fichier .env dépasse la taille autorisée.")
    try:
        return contents.decode("utf-8").splitlines(keepends=True)
    except UnicodeDecodeError:
        raise CredentialStoreError("Le fichier .env n'est pas un texte UTF-8 valide.") from None


def _remove_managed_lines(lines: list[str], names: set[str] | frozenset[str]) -> list[str]:
    remaining = []
    for line in lines:
        match = _ENV_ASSIGNMENT.match(line.rstrip("\r\n"))
        if match is None or match.group(1) not in names:
            remaining.append(line)
    return remaining


def _quote_env_value(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _atomic_write_env(path: Path, contents: bytes) -> None:
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            if os.name != "nt":
                os.chmod(temporary_path, 0o600)
            temporary.write(contents)
            temporary.flush()
            os.fsync(temporary.fileno())
        try:
            target_stat = path.lstat()
        except FileNotFoundError:
            target_stat = None
        if target_stat is not None and not stat.S_ISREG(target_stat.st_mode):
            raise CredentialStoreError(
                "Le fichier .env doit être un fichier régulier, pas un lien symbolique."
            )
        os.replace(temporary_path, path)
    except CredentialStoreError:
        raise
    except OSError:
        raise CredentialStoreError("Écriture atomique du fichier .env impossible.") from None
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink()
            except FileNotFoundError:
                pass
            except OSError:
                raise CredentialStoreError(
                    "Nettoyage du fichier temporaire .env impossible."
                ) from None
