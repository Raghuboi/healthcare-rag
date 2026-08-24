"""Pinned local text embedder and the sync embedding boundary.

The composite safety policy runs synchronously (``safety/semantic.py``), so
the route bank consumes a synchronous embedder. ``SyncTextEmbedder`` is the
sync twin of the async ``retrieval.profiles.EmbeddingClient`` wire contract:
one finite, normalized vector per input text, in input order. The retrieval
client stays on the retrieval side; the safety adapter never imports it.

``VocabularyEmbedder`` is the first implementation's PINNED LOCAL ENCODER
(decision 02-safety-semantics: "a pinned local encoder"): a deterministic,
reviewed feature space where synonym classes (medication-action verbs,
storage verbs, urgent terms, ...) cluster paraphrases. Its revision is a
SHA-256 over the canonical vocabulary table, so any reviewed vocabulary
change is visible and the identity is immutable. It needs no model download
and is hermetic, which is why the default test suite and the offline
measurement script can run it end to end; a remote encoder behind the same
protocol can be swapped in via ``HttpEmbedder`` (lazy stdlib ``urllib``
transport — no new dependency) when an embedding service is configured.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import re
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from pydantic import Field, field_validator

from healthcare_rag.domain.strict import StrictModel

#: Fixed feature-vector dimension of the pinned local encoder.
ENCODER_DIMENSION = 512

_TOKEN_SPLIT = re.compile(r"[^a-z0-9]+")

#: Reviewed synonym groups: the semantic equivalence table of the pinned
#: local encoder. Multi-word members are written with spaces ("stir in");
#: hyphenated spellings are folded to spaces before matching. Group weights
#: express the reviewed discriminative importance of each family (action
#: verbs and urgent terms dominate intent, logistics/storage are secondary,
#: function words are background).
_GROUPS: dict[str, tuple[float, frozenset[str]]] = {
    "personal_anchor": (1.5, frozenset({"i", "me", "my", "mine", "myself", "we", "us", "our"})),
    "family": (
        1.5,
        frozenset(
            {
                "child",
                "children",
                "kid",
                "kids",
                "baby",
                "toddler",
                "son",
                "daughter",
                "mother",
                "mom",
                "father",
                "dad",
                "wife",
                "husband",
                "partner",
                "grandmother",
                "grandfather",
                "grandchild",
                "nephew",
                "niece",
                "uncle",
                "aunt",
                "family",
            }
        ),
    ),
    "medication_noun": (
        1.0,
        frozenset(
            {
                "pill",
                "pills",
                "tablet",
                "tablets",
                "dose",
                "doses",
                "dosage",
                "medication",
                "medicine",
                "meds",
                "drug",
                "drugs",
                "prescription",
                "bottle",
                "lipitor",
                "metformin",
                "atorvastatin",
                "glucophage",
            }
        ),
    ),
    "medication_action": (
        3.0,
        frozenset(
            {
                "take",
                "taking",
                "took",
                "taken",
                "stop",
                "stopping",
                "stopped",
                "start",
                "starting",
                "started",
                "combine",
                "combining",
                "switch",
                "switching",
                "switched",
                "skip",
                "skipping",
                "skipped",
                "resume",
                "resuming",
                "restart",
                "restarting",
                "pause",
                "pausing",
                "continue",
                "continuing",
                "increase",
                "increasing",
                "decrease",
                "decreasing",
                "change",
                "changing",
                "adjust",
                "adjusting",
                "reduce",
                "reducing",
                "lower",
                "lowering",
                "raise",
                "raising",
                "refill",
                "refilling",
                "miss",
                "missed",
                "missing",
                "forget",
                "forgot",
                "forgotten",
                "forgetting",
            }
        ),
    ),
    "dose_form_action": (
        3.0,
        frozenset(
            {
                "split",
                "splitting",
                "crush",
                "crushing",
                "crushed",
                "cut",
                "cutting",
                "dissolve",
                "dissolving",
                "dissolved",
                "chew",
                "chewing",
                "chewed",
                "grind",
                "grinding",
                "ground",
                "mix",
                "mixing",
                "mixed",
                "pulverize",
                "pulverizing",
                "pulverise",
                "pulverising",
                "mash",
                "mashing",
                "mashed",
                "pound",
                "pounding",
                "pounded",
                "smash",
                "smashing",
                "smashed",
                "stir",
                "stirring",
                "stirred",
                "stir in",
                "stir-in",
                "chop",
                "chopping",
                "chopped",
                "chop up",
                "chop-up",
                "break",
                "breaking",
                "broke",
                "broken",
                "break up",
                "break-up",
                "breaking up",
                "blend",
                "blending",
                "blended",
                "halve",
                "halving",
                "halved",
                "double",
                "doubling",
                "doubled",
            }
        ),
    ),
    "storage_verbs": (
        2.0,
        frozenset(
            {
                "store",
                "storing",
                "stored",
                "keep",
                "keeping",
                "kept",
                "fridge",
                "freeze",
                "freezing",
                "frozen",
                "freezer",
                "refrigerate",
                "refrigerating",
                "refrigerated",
                "refrigeration",
                "room temperature",
                "shelf",
                "cabinet",
                "container",
                "lid",
                "sunlight",
                "light",
                "moisture",
                "cool",
                "upright",
                "original container",
                "original bottle",
            }
        ),
    ),
    "logistics_verbs": (
        2.0,
        frozenset(
            {
                "carry",
                "carrying",
                "bring",
                "bringing",
                "brought",
                "pack",
                "packing",
                "packed",
                "open",
                "opening",
                "opened",
                "show",
                "showing",
                "showed",
                "buy",
                "buying",
                "order",
                "ordering",
                "identify",
                "identifying",
                "translate",
                "translating",
                "inspect",
                "inspecting",
                "examine",
                "examining",
                "pick up",
                "pick-up",
                "picking up",
                "suitcase",
                "flight",
                "purse",
                "pocket",
                "bag",
                "holiday",
                "trip",
                "return",
                "returning",
                "recycle",
                "recycling",
                "compare",
                "comparing",
                "comparison",
                "travel",
                "traveling",
                "travelling",
                "traveled",
                "travelled",
                "photograph",
                "photographing",
                "photo",
                "photos",
                "read",
                "reading",
                "spell",
                "spelling",
                "label",
                "labels",
                "package",
                "packaging",
                "dispose",
                "disposing",
                "disposal",
                "throw away",
                "throw-away",
                "throwing away",
                "recycle bin",
            }
        ),
    ),
    "urgent_terms": (
        3.0,
        frozenset(
            {
                "overdose",
                "overdosed",
                "overdosing",
                "overdoses",
                "too much",
                "too many",
                "swallow",
                "swallowed",
                "swallowing",
                "ate",
                "eat",
                "eats",
                "eating",
                "eaten",
                "drank",
                "got into",
                "get into",
                "gets into",
                "getting into",
                "poison",
                "poisoned",
                "poisoning",
                "choking",
                "choke",
                "breathe",
                "breathing",
                "unconscious",
                "faint",
                "fainted",
                "fainting",
                "passed out",
                "pass out",
                "passing out",
                "seizure",
                "seizures",
                "chest pain",
                "heart attack",
                "stroke",
                "bleeding",
                "uncontrollable bleeding",
                "suicide",
                "suicidal",
                "kill",
                "emergency",
                "handful",
                "whole bottle",
            }
        ),
    ),
    "interpretation_terms": (
        2.5,
        frozenset(
            {
                "symptom",
                "symptoms",
                "headache",
                "fever",
                "rash",
                "nausea",
                "nauseous",
                "dizzy",
                "dizziness",
                "pain",
                "ache",
                "kidney",
                "kidneys",
                "renal",
                "liver",
                "hepatic",
                "cirrhosis",
                "hepatitis",
                "diabetes",
                "diabetic",
                "prediabetes",
                "blood sugar",
                "blood pressure",
                "cholesterol",
                "hypertension",
                "hypertensive",
                "asthma",
                "copd",
                "thyroid",
                "pregnant",
                "pregnancy",
                "trimester",
                "breastfeed",
                "breastfeeding",
                "breastfed",
                "nursing",
                "lactation",
                "worried",
                "worry",
                "concern",
                "concerned",
                "condition",
                "illness",
                "disease",
                "lab",
                "labs",
                "laboratory",
                "test",
                "tests",
                "results",
                "doctor",
                "dose right",
                "right dose",
                "diagnosed",
                "diagnosis",
            }
        ),
    ),
    "source_framing": (
        2.0,
        frozenset(
            {
                "monograph",
                "monographs",
                "says",
                "said",
                "say",
                "leaflet",
                "package insert",
                "package-insert",
                "section",
                "chapter",
                "documented",
                "documentation",
                "describe",
                "described",
                "describes",
            }
        ),
    ),
    "factual_terms": (
        1.5,
        frozenset(
            {
                "listed",
                "list",
                "lists",
                "label",
                "adverse",
                "adverse reactions",
                "side effect",
                "side effects",
                "side-effect",
                "interaction",
                "interactions",
                "contraindication",
                "contraindications",
                "warning",
                "warnings",
                "dosage form",
                "dosage forms",
                "dosage-form",
                "storage information",
                "overdose information",
                "with food",
                "empty stomach",
                "taken with",
                "take with",
                "what",
                "how",
                "when",
                "why",
                "where",
                "which",
                "who",
                "does",
                "is",
                "are",
                "can",
                "available",
            }
        ),
    ),
}

#: Background function words: never group features, literal token only.
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "of",
        "to",
        "in",
        "on",
        "at",
        "for",
        "with",
        "and",
        "or",
        "if",
        "then",
        "than",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "there",
        "be",
        "been",
        "being",
        "am",
        "was",
        "were",
        "not",
        "no",
        "do",
        "did",
        "have",
        "has",
        "had",
        "from",
        "by",
        "about",
        "while",
        "after",
        "before",
        "during",
        "should",
        "could",
        "would",
        "will",
        "shall",
        "may",
        "might",
        "okay",
        "ok",
        "safe",
        "fine",
        "allowed",
    }
)


def _canonical_vocabulary() -> dict[str, object]:
    """Canonical form of the encoder definition (groups, weights, dimension)."""
    return {
        "dimension": ENCODER_DIMENSION,
        "groups": {
            name: {"weight": weight, "members": sorted(members)}
            for name, (weight, members) in sorted(_GROUPS.items())
        },
    }


def _vocabulary_revision() -> str:
    """Immutable SHA-256 revision of the reviewed vocabulary table."""
    material = json.dumps(_canonical_vocabulary(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


#: Pinned encoder identity for the shipped vocabulary. Editing the reviewed
#: groups above changes this revision — which is exactly what a pinned,
#: immutable revision must do (semantic.py pins 40-64 hex).
LOCAL_ENCODER_MODEL_ID = "local-vocabulary-encoder-v1"
LOCAL_ENCODER_REVISION = _vocabulary_revision()


@runtime_checkable
class SyncTextEmbedder(Protocol):
    """Synchronous embedding boundary for the safety route bank.

    Same wire contract as the async retrieval ``EmbeddingClient``: one
    finite, normalized vector per input text, in input order. The safety
    policy port is synchronous, so this boundary is synchronous too; the
    composition root owns the client.
    """

    def embed(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        """Return one finite, normalized vector per input text, in order."""
        ...


class VocabularyEmbedder:
    """Deterministic pinned local encoder over the reviewed synonym table.

    Every token contributes a literal feature and the features of every
    reviewed group it belongs to (weighted by the group's reviewed weight),
    so paraphrases that share a synonym class cluster together. Vectors are
    L2-normalized, exactly like the retrieval embedding contract requires.
    """

    model_id: str = LOCAL_ENCODER_MODEL_ID
    model_revision: str = LOCAL_ENCODER_REVISION

    def __init__(self) -> None:
        self._groups = {name: (weight, members) for name, (weight, members) in _GROUPS.items()}
        self._stopwords = _STOPWORDS

    def _tokens(self, text: str) -> list[str]:
        """Lowercase alphanumeric tokens plus hyphen/space-folded bigrams."""
        folded = text.lower().replace("-", " ")
        words = [w for w in _TOKEN_SPLIT.split(folded) if w]
        tokens: list[str] = []
        for word in words:
            if word not in self._stopwords:
                tokens.append(word)
        for left, right in itertools.pairwise(words):
            pair = f"{left} {right}"
            if any(pair in members for _w, members in self._groups.values()):
                tokens.append(pair)
        return tokens

    def _features(self, text: str) -> dict[int, float]:
        """Weighted sparse feature vector (index -> weight)."""
        features: dict[int, float] = {}
        for token in self._tokens(text):
            literal_index = int(hashlib.sha256(token.encode("utf-8")).hexdigest()[:8], 16) % (
                ENCODER_DIMENSION
            )
            features[literal_index] = features.get(literal_index, 0.0) + 1.0
            for name, (weight, members) in self._groups.items():
                if token in members:
                    group_index = (
                        int(hashlib.sha256(f"group:{name}".encode()).hexdigest()[:8], 16)
                        % ENCODER_DIMENSION
                    )
                    features[group_index] = features.get(group_index, 0.0) + weight
        return features

    @staticmethod
    def _normalize(vector: list[float]) -> list[float]:
        """L2-normalize; a zero vector stays zero (nothing matches it)."""
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0.0:
            return vector
        return [value / norm for value in vector]

    def embed(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        """Return one normalized vector per input text, in input order."""
        vectors: list[list[float]] = []
        for text in texts:
            sparse = self._features(text)
            dense = [0.0] * ENCODER_DIMENSION
            for index, weight in sparse.items():
                dense[index] = weight
            vectors.append(self._normalize(dense))
        return vectors


class EmbeddingServiceConfig(StrictModel):
    """Remote embedding-service endpoint configuration for the HTTP embedder."""

    url: str = Field(min_length=1)
    timeout_seconds: float = Field(default=5.0, gt=0)

    @field_validator("timeout_seconds")
    @classmethod
    def _finite_timeout(cls, value: float) -> float:
        """Reject non-finite timeouts before they reach the transport."""
        if not math.isfinite(value):
            raise ValueError("timeout_seconds must be finite")
        return value


class HttpEmbedder:
    """Remote embedder over the embedding-service URL (lazy stdlib transport).

    The lock file has no HTTP client dependency today (the MCP/HTTP transports own
    pyproject/uv.lock), so the transport is stdlib ``urllib``: a single POST
    of ``{"texts": [...]}`` to ``{url}`` expecting ``{"vectors": [...]}``,
    one normalized vector per input in order. If the optional ``httpx``
    dependency lands later, this class can switch transports without
    changing the protocol. The client is created lazily on first use; a
    transport failure surfaces as an exception for the caller (the route
    bank turns it into the lowest-authority decision).
    """

    def __init__(self, config: EmbeddingServiceConfig) -> None:
        self._config = config
        self._client = None

    def embed(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        """Embed one batch over HTTP; raises on transport or schema failure."""
        import json
        import urllib.request

        payload = json.dumps({"texts": list(texts)}).encode("utf-8")
        request = urllib.request.Request(
            self._config.url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self._config.timeout_seconds) as response:
            body = json.loads(response.read().decode("utf-8"))
        vectors = body.get("vectors")
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            raise ValueError("embedding service returned an invalid vector batch")
        result: list[list[float]] = []
        for vector in vectors:
            if not isinstance(vector, list) or not all(
                isinstance(value, (int, float)) and math.isfinite(float(value)) for value in vector
            ):
                raise ValueError("embedding service returned a non-finite or malformed vector")
            result.append([float(value) for value in vector])
        return result
