"""Packaging guardrails for runtime import dependencies."""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _dependency_names() -> set[str]:
    payload = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    deps = payload["project"]["dependencies"]
    return {dep.split("[", 1)[0].split(">", 1)[0].split("=", 1)[0].lower() for dep in deps}


def test_pyproject_declares_runtime_import_dependencies() -> None:
    deps = _dependency_names()

    assert "python-dotenv" in deps
    assert "httpx" in deps


def test_dockerfile_installs_dotenv_for_runtime_image() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")

    assert "python-dotenv" in dockerfile
