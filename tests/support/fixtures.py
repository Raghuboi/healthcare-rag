"""Shared test-data builders.

Plain functions (not pytest fixtures) for values that tests construct with
arguments. The ``request`` builder is deliberately a function: ``request``
is also a built-in pytest fixture name, so a fixture would shadow it.
"""

from __future__ import annotations

from healthcare_rag.domain.requests import UserRequest

DEFAULT_REQUEST_QUERY = "How should Lipitor be stored?"


def request(query: str = DEFAULT_REQUEST_QUERY) -> UserRequest:
    return UserRequest(query=query, correlation_id="test-correlation")
