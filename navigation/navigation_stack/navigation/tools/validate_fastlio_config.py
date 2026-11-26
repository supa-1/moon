#!/usr/bin/env python3
"""Reject stale FAST-LIO quality keys before starting the mapper."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

DEPRECATED_KEY = "min_effect_points"
KEY_LINE = re.compile(r"^(?P<indent>[ \t]*)(?P<key>[A-Za-z0-9_.-]+)\s*:\s*(?P<value>[^#]*?)\s*(?:#.*)?$")


def validate_config(path: Path) -> int:
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"cannot read UTF-8 configuration: {exc}") from exc

    entries = []
    quality_indents = []
    active_quality_indent = None
    for line_number, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        match = KEY_LINE.match(line)
        if match is None:
            continue
        indent = len(match.group("indent").expandtabs(8))
        key = match.group("key")
        value = match.group("value").strip()
        if active_quality_indent is not None and indent <= active_quality_indent:
            active_quality_indent = None
        if key == "quality" and not value:
            active_quality_indent = indent
            quality_indents.append((line_number, indent))
        entries.append((line_number, indent, active_quality_indent, key, value))

    deprecated = [line for line, _, _, key, _ in entries if key == DEPRECATED_KEY]
    if deprecated:
        raise ValueError(
            f"deprecated FAST-LIO key found at line(s) {deprecated}; use "
            "quality.min_effective_points"
        )

    matches = [
        (line, value)
        for line, indent, quality_indent, key, value in entries
        if key == "min_effective_points"
        and quality_indent is not None
        and indent > quality_indent
    ]
    if len(matches) != 1:
        raise ValueError(
            "expected exactly one quality.min_effective_points setting, "
            f"found {len(matches)}"
        )
    _, raw_threshold = matches[0]
    if not re.fullmatch(r"[1-9][0-9]*", raw_threshold):
        raise ValueError("quality.min_effective_points must be a positive integer")
    return int(raw_threshold)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    args = parser.parse_args(argv)
    try:
        threshold = validate_config(args.config)
    except ValueError as exc:
        print(f"Invalid FAST-LIO configuration: {exc}", file=sys.stderr)
        return 2
    print(f"Validated FAST-LIO quality.min_effective_points={threshold}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
