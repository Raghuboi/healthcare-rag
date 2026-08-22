"""Deterministic, trusted validation of generated content.

``domain`` carries the trusted supported-claim contracts created only by the
citation validator; ``normalization`` provides deterministic span
normalization; ``citations`` turns untrusted :class:`GeneratedAnswer`
content into :class:`SupportedAnswer` content (or ``None``) using exact-span
and provenance checks; ``rendering`` accepts only supported content and
never emits untrusted claim text.
"""
