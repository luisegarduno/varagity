"""Unit tests for the OCR benchmark's runner (``run_ocr_benchmark``).

The live run parses the OCR fixtures with both engines and ingests the
fixtures corpus into real containers with real embeddings, so here the
intrinsic measurement, the stores and the embeddings client are faked. The
golden set and the corpus are the shipped ones, and are only read: the
runner resolves the scanned-document questions from them.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from tests.unit.test_eval_strategies import fake_services, steps
from varagity.eval import ocr_benchmark
from varagity.eval.containers import EphemeralStores
from varagity.eval.ocr_benchmark import ENGINES, run_ocr_benchmark
from varagity.ingest.loader import IngestSummary


@pytest.mark.usefixtures("settings_env")
def test_each_engines_ingest_is_analyzed_before_anything_reads_the_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    services = fake_services([])

    def fake_ingest(docs_path: str, **kwargs: Any) -> IngestSummary:
        services.store.events.append("ingest")
        return IngestSummary()

    @contextmanager
    def fake_ephemeral_stores(index_name: str) -> Iterator[EphemeralStores]:
        yield services.stores

    monkeypatch.setattr(ocr_benchmark, "ephemeral_stores", fake_ephemeral_stores)
    monkeypatch.setattr(ocr_benchmark, "get_model", {"embedding": services.embeddings}.__getitem__)
    monkeypatch.setattr(ocr_benchmark, "_measure_intrinsic", lambda *_: {})

    document = run_ocr_benchmark(results_dir=tmp_path / "results", ingest=fake_ingest, verbose=0)

    # One reingest per engine, each analyzed at once; the answer-key check
    # and every retrieval method's searches read the index only after.
    assert steps(services.store.events) == ["ingest", "analyze", "read"] * len(ENGINES)
    assert list(document["engines"]) == list(ENGINES)
