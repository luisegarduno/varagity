"""Route modules of the HTTP API (spec_v2 §4.1).

One module per surface: ``chat`` (SSE streaming), ``conversations``
(CRUD) and ``groups`` (the sidebar's folders), ``system`` (health +
capabilities), ``metrics`` (the Prometheus scrape target, spec_v2 §6). The
corpus (``documents``, ``ingest``), ``graph`` (the message-graph corpus,
ADR-017), ``backups`` (corpus export & restore, ADR-019), ``settings`` and
``evals`` (the saved eval runs behind ``/evals``) routes complete the set.
"""
