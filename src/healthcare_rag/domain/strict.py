"""Shared strict Pydantic configuration for every domain trust boundary."""

from pydantic import BaseModel, ConfigDict


class StrictModel(BaseModel):
    """Base model that rejects coercion and unknown fields at trust boundaries.

    All domain contracts inherit this configuration so that parsing at any
    trust boundary (provider output, eval datasets, serialized outcomes) is
    strict, rejects unknown fields, and cannot be mutated after construction.
    """

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
