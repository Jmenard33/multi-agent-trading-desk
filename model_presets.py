import os
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from agent_trader import MODEL_CONFIG, MODEL_PROVIDER_MODULES, ModelSelection
from economic_assumptions import write_json_atomically

DEFAULT_PRESETS_PATH = Path(__file__).resolve().parent / "model_presets.json"
_SECRET_PATTERN = re.compile(
    r"(?:sk-[A-Za-z0-9_-]{10,}|AIza[A-Za-z0-9_-]{20,}|"
    r"(?:ghp_|github_pat_|hf_|xox[baprs]-)[A-Za-z0-9_-]{10,})",
    re.IGNORECASE,
)


def _reject_secrets(value: str) -> str:
    if _SECRET_PATTERN.search(value):
        raise ValueError("Un profil ne peut pas contenir de clé ou secret.")
    for key, secret in os.environ.items():
        if (re.search(r"KEY|TOKEN|PASSWORD|SECRET|CREDENTIAL", key, re.IGNORECASE)
                and len(secret) >= 8 and secret in value):
            raise ValueError("Un profil ne peut pas contenir de clé ou secret.")
    return value


class ModelPreset(BaseModel):
    model_config = ConfigDict(extra="forbid")

    models: dict[str, ModelSelection]

    @field_validator("models", mode="before")
    @classmethod
    def reject_boolean_temperatures(cls, models: object) -> object:
        if isinstance(models, dict) and any(
            isinstance(selection, dict) and isinstance(selection.get("temperature"), bool)
            for selection in models.values()
        ):
            raise ValueError("La température doit être numérique.")
        return models

    @field_validator("models")
    @classmethod
    def validate_models(cls, models: dict[str, ModelSelection]) -> dict[str, ModelSelection]:
        if set(models) != set(MODEL_CONFIG):
            raise ValueError("Un profil doit contenir exactement les rôles de modèles connus.")
        for selection in models.values():
            if selection.provider not in MODEL_PROVIDER_MODULES:
                raise ValueError("Fournisseur de modèle inconnu.")
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}", selection.model):
                raise ValueError("Identifiant de modèle invalide.")
            _reject_secrets(selection.model)
        return models


class PresetFile(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    version: Literal[1] = 1
    presets: dict[str, ModelPreset] = Field(default_factory=dict)

    @field_validator("presets")
    @classmethod
    def validate_names(cls, presets: dict[str, ModelPreset]) -> dict[str, ModelPreset]:
        for name in presets:
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _.-]{0,63}", name) or name != name.strip():
                raise ValueError("Nom de profil invalide (1 à 64 caractères).")
            _reject_secrets(name)
        return presets


def load_presets(path: Path | None = None) -> PresetFile:
    path = path if path is not None else DEFAULT_PRESETS_PATH
    try:
        contents = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return PresetFile()
    except OSError as error:
        raise ValueError("Lecture des profils de modèles impossible.") from error
    try:
        return PresetFile.model_validate_json(contents)
    except ValueError:
        raise ValueError("Fichier de profils de modèles invalide.") from None


def save_preset(name: str, models: dict, path: Path | None = None) -> None:
    target = path if path is not None else DEFAULT_PRESETS_PATH
    current = load_presets(target)
    if name in current.presets:
        raise ValueError("Ce profil existe déjà ; supprimez-le avant de le remplacer.")
    try:
        validated = PresetFile.model_validate({
            "version": current.version,
            "presets": {**current.presets, name: {"models": models}},
        })
    except ValidationError:
        raise ValueError("Profil de modèles invalide ou contenant un secret.") from None
    write_json_atomically(target, validated.model_dump(mode="json"))


def delete_preset(name: str, path: Path | None = None) -> None:
    target = path if path is not None else DEFAULT_PRESETS_PATH
    current = load_presets(target)
    if name not in current.presets:
        raise ValueError("Profil de modèles introuvable.")
    remaining = {key: value for key, value in current.presets.items() if key != name}
    write_json_atomically(target, PresetFile(presets=remaining).model_dump(mode="json"))
