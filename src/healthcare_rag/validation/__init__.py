"""Deterministic, trusted validation of generated content.

``citations`` turns untrusted :class:`GeneratedAnswer` content into
:class:`SupportedAnswer` content (or ``None``) using exact-span and
provenance checks; the trusted supported-claim contracts themselves live in
:mod:`healthcare_rag.domain.supported` and are created only by the citation
validator; ``normalization`` provides deterministic span normalization;
``rendering`` accepts only supported content and never emits untrusted
claim text.
"""
