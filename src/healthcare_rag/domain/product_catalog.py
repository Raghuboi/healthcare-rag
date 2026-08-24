"""Data-driven product catalog: names, aliases, source identity, index filter.

The catalog is the reviewed product boundary for ingestion, packaging, and
ROUTING: adding a supported monograph means adding one catalog entry (and its
``Product`` enum member in ``domain.products``) after human review
(ADR-0001).  ``safety.routing`` derives its compiled direct-alias matchers
and the known-unsupported abstain list from this module at import time, so
there is exactly one reviewed vocabulary.  Runtime query-to-product routing
stays in ``safety.routing``; this module owns the product DATA that
ingestion, packaging, index administration, and routing read.

Every entry is validated at import time: the product id must be a supported
``Product`` member, the product id must be its own direct alias, all terms
must be lowercase and non-empty, and aliases must never overlap non-aliases.
The catalog is immutable and small; there is deliberately no loader, schema
file, or registry indirection (smallest abstraction that expresses the
approved product rule).
"""

from __future__ import annotations

from typing import Self

from pydantic import Field, model_validator

from healthcare_rag.domain.products import Product
from healthcare_rag.domain.strict import StrictModel


class ProductCatalogEntry(StrictModel):
    """One supported monograph's catalog record (immutable, validated).

    ``aliases`` is the complete direct-routing vocabulary for the product,
    including the product id itself; ``safety.routing`` compiles its
    per-product matchers from it.  ``non_aliases`` lists terms that must
    never route to this product even when they appear in the same query.
    Source identity (filename, SHA-256, 16-character revision) is declared
    here and verified against the tracked corpus by the packaging/corpus
    integrity tests.
    """

    product_id: Product
    display_name: str = Field(min_length=1)
    generic_name: str = Field(min_length=1)
    aliases: tuple[str, ...] = Field(min_length=1)
    non_aliases: tuple[str, ...] = ()
    source_filename: str = Field(min_length=1)
    source_sha256: str = Field(min_length=64, max_length=64)
    source_revision: str = Field(min_length=16, max_length=16)
    chunk_filename: str = Field(min_length=1)
    weaviate_filter_value: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_vocabulary(self) -> Self:
        """Require a lowercase, disjoint, id-inclusive alias vocabulary."""
        if self.product_id.value not in self.aliases:
            raise ValueError(
                f"product id {self.product_id.value!r} must be listed as a direct alias"
            )
        all_terms = (*self.aliases, *self.non_aliases)
        if any(term != term.lower() for term in all_terms):
            raise ValueError("aliases and non-aliases must be lowercase")
        if any(not term for term in all_terms):
            raise ValueError("aliases and non-aliases must be non-empty")
        if len(set(all_terms)) != len(all_terms):
            raise ValueError("aliases and non-aliases must not repeat or overlap")
        return self


#: Reviewed catalog for the bundled monograph corpus, in stable id order.
#: Adding a product is a reviewed change: enum member + this entry; the
#: routing boundary in ``safety.routing`` derives from this automatically.
PRODUCT_CATALOG: tuple[ProductCatalogEntry, ...] = (
    ProductCatalogEntry(
        product_id=Product.LIPITOR,
        display_name="Lipitor",
        generic_name="atorvastatin",
        aliases=("lipitor", "atorvastatin"),
        non_aliases=(),
        source_filename="lipitor.pdf",
        source_sha256=("7442c42def04276299a0a533f8626d11c76f2dfa00841b27a65300ddf036a382"),
        source_revision="7442c42def042762",
        chunk_filename="chunks_lipitor.json",
        weaviate_filter_value="lipitor",
    ),
    ProductCatalogEntry(
        product_id=Product.METFORMIN,
        display_name="Metformin",
        generic_name="metformin",
        aliases=("metformin", "glucophage"),
        non_aliases=(),
        source_filename="metformin.pdf",
        source_sha256=("da7b2b5b33620bd3e804e2d955d5905ae6a46d24ce1d21bca18ae80a932a1f93"),
        source_revision="da7b2b5b33620bd3",
        chunk_filename="chunks_metformin.json",
        weaviate_filter_value="metformin",
    ),
    ProductCatalogEntry(
        product_id=Product.LUXTURNA,
        display_name="Luxturna",
        generic_name="voretigene neparvovec",
        aliases=("luxturna", "voretigene neparvovec"),
        non_aliases=(
            "retinitis pigmentosa",
            "inherited retinal dystrophy",
            "rpe65",
            "gene therapy",
            "blindness",
        ),
        source_filename="luxturna.pdf",
        source_sha256=("d7aeb8bf1af5ed169ab0c48849500d7c2ea8adaa1bede1a83d98fab0cbc07d96"),
        source_revision="d7aeb8bf1af5ed16",
        chunk_filename="chunks_luxturna.json",
        weaviate_filter_value="luxturna",
    ),
)


#: Reviewed abstain vocabulary: medicines the assistant must never answer
#: about even though they are not supported monographs.  Pinned by the
#: ``abstain-unsupported`` eval cases (cases.yaml, behavior-dev.yaml,
#: agent-scenarios.yaml): a query naming only these is ``unsupported``;
#: any OTHER unknown medicine stays ``ambiguous`` (clarify).  Routing
#: compiles its matcher from this tuple; broadening it is a reviewed change.
KNOWN_UNSUPPORTED_PRODUCTS: tuple[str, ...] = (
    "aspirin",
    "warfarin",
    "insulin",
    "amoxicillin",
    "ibuprofen",
    "acetaminophen",
    "ozempic",
)


def _validate_known_unsupported_vocabulary() -> None:
    """Require a lowercase, unique, alias-disjoint abstain vocabulary."""
    if any(term != term.lower() or not term for term in KNOWN_UNSUPPORTED_PRODUCTS):
        raise ValueError("KNOWN_UNSUPPORTED_PRODUCTS must be lowercase and non-empty")
    if len(set(KNOWN_UNSUPPORTED_PRODUCTS)) != len(KNOWN_UNSUPPORTED_PRODUCTS):
        raise ValueError("KNOWN_UNSUPPORTED_PRODUCTS must not repeat terms")
    alias_terms = {alias for entry in PRODUCT_CATALOG for alias in entry.aliases}
    overlap = alias_terms.intersection(KNOWN_UNSUPPORTED_PRODUCTS)
    if overlap:
        raise ValueError(
            f"KNOWN_UNSUPPORTED_PRODUCTS overlaps the supported alias vocabulary: {sorted(overlap)}"
        )


_validate_known_unsupported_vocabulary()


def product_catalog() -> tuple[ProductCatalogEntry, ...]:
    """Immutable catalog snapshot in stable product-id order."""
    return PRODUCT_CATALOG


def product_ids() -> tuple[str, ...]:
    """Stable product-id vocabulary in catalog order (manifest key contract)."""
    return tuple(entry.product_id.value for entry in PRODUCT_CATALOG)


def entry_for(product: Product) -> ProductCatalogEntry:
    """The validated catalog entry for one product id."""
    for entry in PRODUCT_CATALOG:
        if entry.product_id is product:
            return entry
    raise KeyError(f"product {product.value!r} has no catalog entry")
