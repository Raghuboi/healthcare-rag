"""Trusted rendering of supported outcomes.

:func:`render_supported` accepts only :class:`SupportedAnswer` content — the
output of the deterministic citation validator — and builds the final
message from validated quotes and evidence markers only. Untrusted claim
text is never included; the module never imports generation types, so a
draft or unvalidated claim cannot even type-check here.
"""

from __future__ import annotations

from healthcare_rag.validation.domain import SupportedAnswer


def render_supported(supported: SupportedAnswer) -> str:
    """Render only claims that have already passed deterministic validation.

    The rendered message is built from validated quotes and evidence markers
    only; untrusted claim text is never included.
    """
    lines: list[str] = []
    for claim in supported.claims:
        quotes = " ".join(dict.fromkeys(citation.quote for citation in claim.citations))
        markers = " ".join(
            f"[{evidence_id}]"
            for evidence_id in dict.fromkeys(citation.evidence_id for citation in claim.citations)
        )
        lines.append(f"{quotes} {markers}")
    return "\n\n".join(lines)
