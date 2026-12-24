"""Small utility helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from textwrap import dedent


def slugify(value: str) -> str:
    """Return a filesystem-friendly slug."""

    slug = re.sub(r"[^a-zA-Z0-9_.-]+", "-", value.strip().lower()).strip("-")
    return slug or "run"


def unwrap_tagged(payload: object) -> tuple[str, dict[str, object]] | None:
    """Return ``(tag, body)`` for Skulk's tagged-union JSON objects."""

    if not isinstance(payload, dict) or len(payload) != 1:
        return None
    key = next(iter(payload))
    value = payload[key]
    if not isinstance(key, str) or not isinstance(value, dict):
        return None
    return key, value


def extract_first_code_block(text: str) -> str | None:
    """Extract the first fenced code block body from text."""

    match = re.search(r"```(?:[a-zA-Z0-9_-]+)?\s*\n(.*?)```", text, re.DOTALL)
    if match is None:
        return None
    return match.group(1).strip()


@dataclass(frozen=True)
class CodeBlock:
    """One fenced Markdown code block."""

    language: str
    body: str
    closed: bool


def extract_code_blocks(text: str) -> list[CodeBlock]:
    """Return every fenced code block in order, including one left unclosed.

    Follows Markdown's rule that a fence ends only at a line holding at least as
    many of the same marker, so markers inside the code do not end it early.
    """

    blocks: list[CodeBlock] = []
    marker = ""
    language = ""
    lines: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if marker:
            if len(stripped) >= len(marker) and set(stripped) == {marker[0]}:
                blocks.append(CodeBlock(language, dedent("\n".join(lines)), True))
                marker = ""
            else:
                lines.append(line)
            continue
        opening = re.match(r"(`{3,}|~{3,})\s*([^\s`]*)[^`]*$", stripped)
        if opening is not None:
            marker, language, lines = opening[1], opening[2].lower(), []
    if marker:
        blocks.append(CodeBlock(language, dedent("\n".join(lines)), False))
    return blocks


def maybe_write_artifact(output_dir: Path, name: str, text: str) -> Path:
    """Write a generated artifact and return its path."""

    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / name
    path.write_text(text)
    return path

