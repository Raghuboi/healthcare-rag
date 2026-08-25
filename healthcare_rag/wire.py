"""Neutral wire identity shared by the inbound transports and diagnostics."""

#: The single stable public model id served by the OpenAI-compatible
#: transport. It names the monograph-grounded assistant (the application
#: runtime behind it), not a provider checkpoint; it is distinct from the
#: configured provider generation model (``GENERATION_MODEL``), which never
#: appears on this wire.
MODEL_ID = "healthcare-rag-v1"
