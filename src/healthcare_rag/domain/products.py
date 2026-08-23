"""Supported product wire identifiers for the bundled monograph corpus.

``Product`` values are stable wire identifiers used in evidence, decisions,
eval datasets, and serialized outcomes; renaming one is a cross-cutting
change.  Per-product metadata (display and generic names, direct aliases,
source identity, index filter) is data-driven and lives in
``healthcare_rag.domain.product_catalog``; this enum is the reviewed id
vocabulary the catalog validates against, so the two can never drift apart.
"""

from enum import StrEnum


class Product(StrEnum):
    """A monograph product the assistant is allowed to answer about.

    Values are stable wire identifiers used in evidence, decisions, eval
    datasets, and serialized outcomes; renaming one is a cross-cutting change.
    """

    # Adding a product is a reviewed change: this enum member, a validated
    # entry in ``domain.product_catalog``, and the routing boundary in
    # ``safety.routing`` must all land together. Keep this docstring stable:
    # it is embedded in the generated eval dataset schema (evals/schema.json),
    # and changing it requires an evals-owned regeneration.
    LIPITOR = "lipitor"
    METFORMIN = "metformin"
    LUXTURNA = "luxturna"
