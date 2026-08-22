"""Supported product vocabulary for the bundled monograph corpus."""

from enum import StrEnum


class Product(StrEnum):
    """A monograph product the assistant is allowed to answer about.

    Values are stable wire identifiers used in evidence, decisions, eval
    datasets, and serialized outcomes; renaming one is a cross-cutting change.
    """

    LIPITOR = "lipitor"
    METFORMIN = "metformin"
