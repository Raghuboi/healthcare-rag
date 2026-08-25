"""Adapter-owned Weaviate collection preparation for the UNTOUCHED baseline.

Why this exists
---------------
The untouched baseline's ``healthcare_rag/storage/vector_store.py`` creates
collections with ``Configure.Vectorizer.text2vec_openai()`` and NO ``baseURL``
— Weaviate would call ``https://api.openai.com`` for embeddings, which the
demo environment must not do. This adapter-owned command creates the SAME
collections the baseline would create (identical properties, identical
vectorizer module and defaults) with ONE transport difference: the
``text2vec-openai`` ``baseURL`` points at the adapter's local bridge
(``demo/baseline-adapter/bridge.py``), which serves embeddings from the local
TEI service. The baseline's own ``vector_store.py`` then observes the
collections already exist and imports through its original code unchanged.

Fairness: this file is adapter-owned (``demo/baseline-adapter/``); it changes
no baseline code. The collection properties and vectorizer semantics are read
from the baseline source (``EXPECTED_PROPERTIES`` +
``Configure.Vectorizer.text2vec_openai()`` defaults) and reproduced verbatim,
plus the documented ``baseURL`` transport override.

Usage::

    export OPENAI_API_KEY=<any non-empty value; the bridge ignores it for TEI>
    python demo/baseline-adapter/prepare.py --bridge-url http://172.17.0.1:8111
    python demo/baseline-adapter/prepare.py --recreate --bridge-url http://172.17.0.1:8111
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

# The template package lives at the repository root; make it importable so
# this prep command reads the baseline's own EXPECTED_PROPERTIES verbatim.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from healthcare_rag.storage.vector_store import EXPECTED_PROPERTIES  # noqa: E402

import weaviate  # noqa: E402
from weaviate.classes.config import Configure, DataType, Property  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("baseline_prepare")

DEFAULT_COLLECTIONS = ["Lipitor", "Metformin"]
DEFAULT_BRIDGE_PORT = 8111


def detect_host_gateway() -> str:
    """Best-effort detection of the Docker host gateway (container->host).

    The Weaviate container may sit on a compose network (e.g.
    healthcare-rag_default, gateway 172.27.0.1) rather than docker0, so we
    first ask docker for the gateway of the container publishing port 8080.
    """
    try:
        out = subprocess.run(
            ["docker", "ps", "--filter", "publish=8080", "--format", "{{.Names}}"],
            capture_output=True, text=True, timeout=15,
        )
        names = [n for n in out.stdout.splitlines() if n.strip()]
        if names:
            inspect = subprocess.run(
                ["docker", "inspect", names[0], "--format",
                 "{{range $k,$v := .NetworkSettings.Networks}}{{$v.Gateway}} {{end}}"],
                capture_output=True, text=True, timeout=15,
            )
            gateways = inspect.stdout.split()
            if gateways:
                return gateways[0]
    except Exception as exc:  # pragma: no cover
        logger.warning("container gateway auto-detect failed (%s)", exc)
    try:
        out = subprocess.run(
            ["docker", "network", "inspect", "bridge", "--format",
             "{{range .IPAM.Config}}{{.Gateway}}{{end}}"],
            capture_output=True, text=True, timeout=15,
        )
        gateway = out.stdout.strip()
        if gateway:
            return gateway
    except Exception as exc:  # pragma: no cover
        logger.warning("docker0 gateway auto-detect failed (%s)", exc)
    return "172.17.0.1"


def bridge_url_from_args(args: argparse.Namespace) -> str:
    if args.bridge_url:
        return args.bridge_url.rstrip("/")
    gateway = detect_host_gateway()
    return f"http://{gateway}:{args.bridge_port}"


def connect(args: argparse.Namespace) -> weaviate.WeaviateClient:
    """Connect exactly like the baseline's ``connect_to_weaviate``."""
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        logger.error("OPENAI_API_KEY environment variable not set (any non-empty value works; "
                     "the bridge serves embeddings from local TEI).")
        raise SystemExit(1)
    client = weaviate.connect_to_local(
        skip_init_checks=False,
        host=args.weaviate_host,
        port=args.weaviate_port,
        grpc_port=args.weaviate_grpc_port,
        headers={"X-OpenAI-Api-Key": key},
    )
    if not client.is_ready():
        raise SystemExit(1)
    logger.info("connected to Weaviate at %s:%s", args.weaviate_host, args.weaviate_port)
    return client


def create_collection(client: weaviate.WeaviateClient, name: str, bridge_url: str) -> None:
    """Recreate the baseline collection schema with the bridge baseURL.

    Properties are read verbatim from the baseline's EXPECTED_PROPERTIES; the
    vectorizer is the baseline's Configure.Vectorizer.text2vec_openai() with
    its defaults, plus the single documented transport override: baseURL.
    """
    if client.collections.exists(name):
        logger.warning("collection '%s' already exists; deleting (use --recreate semantics)", name)
        client.collections.delete(name)
    properties = [
        Property(name=prop_name, data_type=prop_type)
        for prop_name, prop_type in EXPECTED_PROPERTIES.items()
    ]
    client.collections.create(
        name,
        vectorizer_config=Configure.Vectorizer.text2vec_openai(base_url=bridge_url),
        properties=properties,
    )
    logger.info("collection '%s' created (text2vec-openai baseURL=%s)", name, bridge_url)


def verify_schema(client: weaviate.WeaviateClient, names: list[str]) -> None:
    """Read back the class configs and print the vectorizer baseURL proof."""
    schema = None
    try:
        resp = client._connection.get(path="/schema")
        schema = resp.json()
    except Exception:
        schema = None
    if schema is None:
        for name in names:
            col = client.collections.get(name)
            cfg = col.config.get()
            logger.info("collection '%s' properties=%s", name, [p.name for p in cfg.properties])
        return
    for cls in schema.get("classes", []):
        if cls.get("class") in names:
            vconf = cls.get("vectorizer")
            mod = cls.get("moduleConfig", {}).get("text2vec-openai", {})
            props = [p.get("name") for p in cls.get("properties", [])]
            logger.info(
                "schema read-back '%s': vectorizer=%s baseURL=%s properties=%s",
                cls.get("class"), vconf, mod.get("baseURL"), props,
            )


def smoke_bridge(bridge_url: str) -> None:
    """Host-side smoke: the bridge must answer /healthz."""
    import urllib.request

    try:
        with urllib.request.urlopen(f"{bridge_url}/healthz", timeout=10) as resp:
            body = json.loads(resp.read().decode())
            logger.info("bridge /healthz on host: %s (model=%s)", resp.status, body.get("model"))
    except Exception as exc:
        logger.error("bridge /healthz on host FAILED: %s", exc)
        raise SystemExit(1)


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--collections", nargs="+", default=DEFAULT_COLLECTIONS)
    parser.add_argument("--bridge-url", default=None, help="bridge base URL (e.g. http://172.17.0.1:8111)")
    parser.add_argument("--bridge-port", type=int, default=DEFAULT_BRIDGE_PORT)
    parser.add_argument("--weaviate-host", default=os.getenv("WEAVIATE_HOST", "127.0.0.1"))
    parser.add_argument("--weaviate-port", type=int, default=int(os.getenv("WEAVIATE_PORT", "8080")))
    parser.add_argument("--weaviate-grpc-port", type=int, default=int(os.getenv("WEAVIATE_GRPC_PORT", "50051")))
    parser.add_argument("--recreate", action="store_true", help="delete existing collections first")
    args = parser.parse_args()

    bridge_url = bridge_url_from_args(args)
    logger.info("bridge baseURL for Weaviate text2vec-openai: %s", bridge_url)

    client = connect(args)
    try:
        for name in args.collections:
            if args.recreate and client.collections.exists(name):
                logger.info("deleting existing collection '%s' (--recreate)", name)
                client.collections.delete(name)
            if client.collections.exists(name):
                logger.warning(
                    "collection '%s' already exists — leaving untouched (the baseline's "
                    "vector_store.py will observe it and import through its original code)",
                    name,
                )
                continue
            create_collection(client, name, bridge_url)
        verify_schema(client, args.collections)
    finally:
        client.close()

    smoke_bridge(bridge_url)
    logger.info("preparation complete: collections %s ready for the untouched "
                "healthcare_rag/storage/vector_store.py import", args.collections)
    return 0


if __name__ == "__main__":
    sys.exit(main())
