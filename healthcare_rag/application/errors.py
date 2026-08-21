"""Typed dependency failures translated by the application boundary."""


class HealthcareRagError(Exception):
    """Base class for expected internal failures."""


class RetrievalFailure(HealthcareRagError):
    """The evidence dependency was unavailable or returned an invalid result."""


class GenerationFailure(HealthcareRagError):
    """The generation dependency was unavailable or returned malformed output."""
