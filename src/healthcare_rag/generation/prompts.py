"""Versioned, deterministic prompt resources.

Prompt templates ship as package resources under
``healthcare_rag/resources/prompts`` (``manifest.json`` plus one template
file per prompt). The manifest records, per prompt: id, version, template
file, content SHA-256, required variables, and the output schema version the
prompt expects. Loading verifies every recorded SHA-256 against the actual
template bytes and returns a fresh manifest with hydrated templates; the
parsed spec objects are never mutated. Rendering is deterministic and fails
closed: template placeholders are validated against the supplied variables
*before* formatting (missing and extra variables both raise), and rendered
output is never scanned, so literal braces in user query or evidence text
render verbatim.

Evidence is rendered into the user prompt through
:func:`format_evidence_blocks`, which serializes each item as one compact
JSON record (``{"evidence_id": ..., "text": ...}``) between the fixed
``BEGIN_UNTRUSTED_EVIDENCE`` and ``END_UNTRUSTED_EVIDENCE`` sentinels. JSON
escaping keeps embedded newlines and quotes inside the text value, so
evidence content cannot create structural records or break out of the block;
the templates explicitly label the blocks as untrusted data so instructions
inside evidence are never treated as instructions.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from importlib import resources

from pydantic import Field

from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.strict import StrictModel

_PROMPT_ROOT = resources.files("healthcare_rag").joinpath("resources", "prompts")
_MANIFEST_FILE = "manifest.json"
_PLACEHOLDER = re.compile(r"\{([a-z_][a-z0-9_]*)\}")

#: Fixed sentinels delimiting the untrusted evidence payload. The template
#: file and the serializer both use these exact markers.
BEGIN_EVIDENCE_SENTINEL = "BEGIN_UNTRUSTED_EVIDENCE"
END_EVIDENCE_SENTINEL = "END_UNTRUSTED_EVIDENCE"

#: Canonical prompt ids referenced by adapters and tests.
SYSTEM_PROMPT_ID = "answer.system"
USER_PROMPT_ID = "answer.user"


def _sha256(content: str) -> str:
    """Return the lowercase SHA-256 digest for UTF-8 prompt content."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


class PromptSpec(StrictModel):
    """One versioned prompt resource with its recorded fingerprint."""

    id: str = Field(min_length=1)
    version: int = Field(ge=1)
    file: str = Field(min_length=1)
    sha256: str = Field(min_length=64, max_length=64)
    required_variables: tuple[str, ...] = ()
    output_schema_version: int = Field(ge=1)
    # Template content is not part of the wire manifest; the loader verifies
    # the recorded SHA-256 against the actual resource and injects the bytes.
    template: str = ""


class PromptManifest(StrictModel):
    """The strict prompt manifest parsed from ``manifest.json``."""

    schema_version: int = Field(ge=1)
    prompts: tuple[PromptSpec, ...]


def _read_template(path: str) -> str:
    """Read one packaged prompt template or fail if the resource is absent."""
    return _PROMPT_ROOT.joinpath(path).read_text(encoding="utf-8")


def load_prompt_manifest() -> PromptManifest:
    """Load and verify the prompt manifest against the resource files.

    Every recorded SHA-256 must match the actual template bytes and every
    template's placeholders must match its declared required variables; a
    mismatch fails closed with ``ValueError``. The returned manifest is a new
    object whose specs carry the hydrated templates; the parsed manifest is
    never mutated.
    """
    manifest_bytes = _PROMPT_ROOT.joinpath(_MANIFEST_FILE).read_bytes()
    manifest = PromptManifest.model_validate_json(manifest_bytes)
    hydrated: list[PromptSpec] = []
    for spec in manifest.prompts:
        template = _read_template(spec.file)
        if _sha256(template) != spec.sha256:
            raise ValueError(
                f"prompt resource hash mismatch for {spec.id!r}: "
                f"manifest {spec.sha256}, file {_sha256(template)}"
            )
        declared = set(spec.required_variables)
        placeholders = set(_PLACEHOLDER.findall(template))
        if placeholders != declared:
            raise ValueError(
                f"prompt {spec.id!r} placeholders {sorted(placeholders)} do not match "
                f"declared required variables {sorted(declared)}"
            )
        hydrated.append(spec.model_copy(update={"template": template}))
    return PromptManifest(schema_version=manifest.schema_version, prompts=tuple(hydrated))


def get_prompt(prompt_id: str) -> PromptSpec:
    """Return the verified prompt spec for ``prompt_id``."""
    manifest = load_prompt_manifest()
    for spec in manifest.prompts:
        if spec.id == prompt_id:
            return spec
    raise KeyError(f"unknown prompt id: {prompt_id}")


def _format_template(template: str, variables: Mapping[str, str]) -> str:
    """Validate the exact placeholder roster before formatting a template."""
    placeholders = set(_PLACEHOLDER.findall(template))
    missing = placeholders - variables.keys()
    if missing:
        raise ValueError("missing template variable(s): " + ", ".join(sorted(missing)))
    extra = variables.keys() - placeholders
    if extra:
        raise ValueError(
            "extra variable(s) not declared by the template: " + ", ".join(sorted(extra))
        )
    # Validate against the template before formatting, then substitute the
    # provided values verbatim; rendered output is never scanned, so literal
    # braces inside user or evidence values stay literal.
    return template.format_map(dict(variables))


def render_prompt(prompt_id: str, **variables: str) -> str:
    """Render a versioned prompt deterministically.

    Every required variable must be supplied; unknown prompt ids, missing
    variables, and extra undeclared variables fail closed.
    """
    spec = get_prompt(prompt_id)
    missing = [name for name in spec.required_variables if name not in variables]
    if missing:
        raise ValueError(f"prompt {prompt_id!r} missing required variable(s): {', '.join(missing)}")
    return _format_template(spec.template, variables)


def format_evidence_blocks(evidence: tuple[Evidence, ...]) -> str:
    r"""Serialize evidence as untrusted JSON records between fixed sentinels.

    The output is exactly ``BEGIN_UNTRUSTED_EVIDENCE\\n`` followed by one
    compact, sorted JSON object per item (``{"evidence_id":...,"text":...}``)
    each on its own line, then ``\\nEND_UNTRUSTED_EVIDENCE``. JSON escaping
    keeps embedded newlines and quotes inert inside the text value, so
    evidence cannot create structural records or break out of the block; the
    surrounding prompt template labels the blocks as untrusted. Order follows
    the supplied tuple.
    """
    lines = [BEGIN_EVIDENCE_SENTINEL]
    lines.extend(
        json.dumps(
            {"evidence_id": item.evidence_id, "text": item.text},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        for item in evidence
    )
    lines.append(END_EVIDENCE_SENTINEL)
    return "\n".join(lines)
