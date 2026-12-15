from __future__ import annotations

import hashlib
import importlib.metadata
import pickle
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from importlib import resources
from importlib.resources.abc import Traversable
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Any

import joblib
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sklearn.base import BaseEstimator

from lib.utils.artifacts import ArtifactFile


class FeatureBlock(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    n_features: int = Field(gt=0)


class InputSchema(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    schema_: str = Field(alias="schema")
    dtype: str
    blocks: list[FeatureBlock] = Field(min_length=1)
    class_names: list[str] = Field(default_factory=list)


class ReleaseManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    format_version: int = Field(default=1, frozen=True)
    model_id: str
    release: str
    task: str
    loader: str
    weight_roles: list[str] = Field(min_length=1)
    artifacts: dict[str, ArtifactFile]
    input: InputSchema
    config: dict[str, Any] = Field(default_factory=dict)
    environment: dict[str, Any] = Field(default_factory=dict)
    provenance: dict[str, Any] = Field(default_factory=dict)

    @field_validator("model_id", "release")
    @classmethod
    def safe_identity(cls, value: str) -> str:
        path = PurePosixPath(value)
        if not value or path.is_absolute() or ".." in path.parts or "." in path.parts:
            raise ValueError("Model identity requires safe relative paths")
        return value


def _root(value: Path | Traversable | None) -> Path | Traversable:
    return resources.files("models") if value is None else value


def _release_root(root: Path | Traversable, model_id: str, release: str) -> Traversable:
    for value in (model_id, release):
        path = PurePosixPath(value)
        if not value or path.is_absolute() or ".." in path.parts or "." in path.parts:
            raise ValueError("Unsafe model identity")
    return root.joinpath(model_id, release)


def read_release_manifest(
    model_id: str, release: str, *, root: Path | Traversable | None = None
) -> ReleaseManifest:
    directory = _release_root(_root(root), model_id, release)
    manifest = ReleaseManifest.model_validate_json(directory.joinpath("manifest.json").read_text())
    if manifest.model_id != model_id or manifest.release != release:
        raise ValueError("Manifest identity differs from the release directory")
    if missing := set(manifest.weight_roles).difference(manifest.artifacts):
        raise ValueError(f"Missing weight entries: {sorted(missing)}")
    return manifest


@contextmanager
def model_file(
    model_id: str, release: str, role: str, *, root: Path | Traversable | None = None
) -> Iterator[Path]:
    registry_root = _root(root)
    manifest = read_release_manifest(model_id, release, root=registry_root)
    if role not in manifest.artifacts:
        raise ValueError(f"Unknown model artifact role {role!r}")
    entry = manifest.artifacts[role]
    resource = _release_root(registry_root, model_id, release).joinpath(entry.path)
    with resources.as_file(resource) as path:
        if path.stat().st_size != entry.bytes:
            raise ValueError(f"Artifact size mismatch: {path}")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != entry.sha256:
                raise ValueError(f"Artifact digest mismatch: {path}")
        yield path


def load_pickle[T](
    model_id: str,
    release: str,
    *,
    expected_type: type[T],
    root: Path | Traversable | None = None,
) -> T:
    registry_root = _root(root)
    manifest = read_release_manifest(model_id, release, root=registry_root)
    if manifest.loader != "sklearn_pickle":
        raise ValueError(f"Unsupported model loader {manifest.loader!r}")
    with model_file(model_id, release, "weights", root=registry_root) as path:
        with path.open("rb") as stream:
            model = pickle.load(stream)
    if not isinstance(model, expected_type):
        raise TypeError(f"Loaded model is not a {expected_type.__name__}")
    return model


@contextmanager
def materialize_artifact(
    model_id: str,
    release: str,
    role: str,
    *,
    root: Path | Traversable | None = None,
) -> Iterator[Path]:
    registry_root = _root(root)
    manifest = read_release_manifest(model_id, release, root=registry_root)
    if role in manifest.artifacts:
        with model_file(model_id, release, role, root=registry_root) as path:
            yield path
        return
    record = manifest.config["assembled_artifacts"][role]
    roles = [item for item in manifest.weight_roles if item.startswith(f"{role}_")]
    if roles != record["roles"] or len(roles) != len(set(roles)):
        raise ValueError(f"Invalid {role} shard sequence")
    digest = hashlib.sha256()
    size = 0
    with TemporaryDirectory() as directory:
        destination = Path(directory) / "artifact.bin"
        with destination.open("wb") as output:
            for item in record["roles"]:
                with model_file(model_id, release, item, root=registry_root) as path:
                    with path.open("rb") as source:
                        while chunk := source.read(8 * 1024**2):
                            output.write(chunk)
                            digest.update(chunk)
                            size += len(chunk)
        if size != record["bytes"] or digest.hexdigest() != record["sha256"]:
            raise ValueError(f"Invalid {role} assembled digest or byte count")
        yield destination


def validate_environment(environment: Mapping[str, Any]) -> None:
    for package, expected_value in environment.items():
        if package == "python":
            continue
        expected = str(expected_value)
        actual = importlib.metadata.version(package)
        current = actual.split("+", 1)[0] if package == "torch" else actual
        if current != expected:
            raise ValueError(f"{package} {expected} is required; current is {actual}")


def load_joblib[T](
    model_id: str,
    release: str,
    role: str = "weights",
    *,
    expected_type: type[T] = BaseEstimator,
    root: Path | Traversable | None = None,
) -> T:
    registry_root = _root(root)
    manifest = read_release_manifest(model_id, release, root=registry_root)
    if manifest.loader != "joblib_sharded_v1":
        raise ValueError(f"Unsupported model loader {manifest.loader!r}")
    environment = (
        manifest.config["tabpfn"]["environment"]
        if role.startswith("tabpfn_")
        else manifest.environment
    )
    validate_environment(environment)
    with materialize_artifact(model_id, release, role, root=registry_root) as path:
        model = joblib.load(path)
    if not isinstance(model, expected_type):
        raise TypeError(f"Loaded model is not a {expected_type.__name__}")
    return model
