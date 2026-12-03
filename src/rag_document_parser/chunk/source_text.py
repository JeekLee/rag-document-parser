from __future__ import annotations

from collections.abc import Iterable, Mapping

from ..models import EvidenceItem


def join_source_parts(parts: Iterable[tuple[str, EvidenceItem]]) -> str:
    """Join evidence sources, emitting generated section context at transitions.

    Only a leading marker matching the item's full section path is eligible.
    Literal body lines and the evidence itself are never rewritten. State is
    local to one chunk, so a new chunk keeps its initial section context.
    """
    result: list[str] = []
    active_section: tuple[str, ...] | None = None
    for text, item in parts:
        common = item.metadata.get("common")
        path = common.get("section_path") if isinstance(common, Mapping) else None
        section = (
            tuple(path)
            if isinstance(path, list) and path and all(isinstance(part, str) for part in path)
            else None
        )
        prefix = f"section: {' > '.join(section)}\n" if section else ""
        if prefix and text.startswith(prefix) and text != item.content:
            if section == active_section:
                text = text[len(prefix):]
            active_section = section
        elif section != active_section:
            # A different or unknown scope without a marker cannot establish
            # context for later items. An unprefixed table in the same scope can.
            active_section = None
        if text:
            result.append(text)
    return "\n\n".join(result)
