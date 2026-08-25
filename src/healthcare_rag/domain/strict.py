"""Shared strict Pydantic configuration for every domain trust boundary."""

from pydantic import BaseModel, ConfigDict


class StrictModel(BaseModel):
    """Base model that rejects coercion and unknown fields at trust boundaries."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
