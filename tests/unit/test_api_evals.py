"""Unit tests for the eval routes: the saved runs behind ``/evals``.

The folder is a ``tmp_path`` swapped in through the ``get_results_dir``
dependency; the run files are the documents ``test_cli_eval.py`` builds,
saved as the evals save them.
"""

from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from tests.unit.test_cli_eval import chat_doc, cookbook_doc, graph_doc
from tests.unit.test_eval_runs import COOKBOOK_RUN, stamped, write_run
from varagity.api.deps import get_results_dir
from varagity.api.main import create_app
from varagity.api.routes import evals as evals_routes
from varagity.eval.evaluate import RESULTS_DIR


def make_app(results_dir: Path) -> FastAPI:
    application = create_app()
    application.dependency_overrides[get_results_dir] = lambda: results_dir
    return application


async def request(app: FastAPI, method: str, path: str, **kwargs: Any) -> httpx.Response:
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://api") as client:
        return await client.request(method, path, **kwargs)


class TestListEvalRuns:
    async def test_lists_every_run_newest_first(self, tmp_path: Path) -> None:
        graph_run = "20260803T142803Z-graph"
        chat_run = "20260719T081214Z-chat"
        cookbook = write_run(tmp_path, COOKBOOK_RUN, stamped(cookbook_doc(), COOKBOOK_RUN))
        write_run(tmp_path, graph_run, stamped(graph_doc(), graph_run))
        write_run(tmp_path, chat_run, stamped(chat_doc(), chat_run, corpus="tests/fixtures/corpus"))
        (tmp_path / ".gitkeep").write_bytes(b"")

        response = await request(make_app(tmp_path), "GET", "/api/evals")

        assert response.status_code == 200
        listed = response.json()
        assert [run["name"] for run in listed] == [COOKBOOK_RUN, graph_run, chat_run]
        assert listed[0] == {
            "name": COOKBOOK_RUN,
            "kind": "cookbook_retrieval",
            "timestamp": "2026-12-03T22:40:04.430108Z",
            "corpus": "anthropics/claude-cookbooks@ed9b068",
            "n_queries": 248,
            "chartable": True,
            "size_bytes": cookbook.stat().st_size,
        }
        assert listed[1]["corpus"] == "smoke"
        assert listed[1]["chartable"] is False
        assert listed[2]["n_queries"] == 4
        assert listed[2]["corpus"] == "tests/fixtures/corpus"

    async def test_a_half_written_run_lists_as_unreadable(self, tmp_path: Path) -> None:
        name = "20261203T230000Z-cookbook"
        (tmp_path / f"{name}.json").write_text('{"kind": "cookbook_retr', encoding="utf-8")

        listed = (await request(make_app(tmp_path), "GET", "/api/evals")).json()

        assert listed == [
            {
                "name": name,
                "kind": "unreadable",
                "timestamp": "2026-12-03T23:00:00Z",
                "corpus": None,
                "n_queries": None,
                "chartable": False,
                "size_bytes": 23,
            }
        ]

    async def test_a_missing_folder_lists_nothing(self, tmp_path: Path) -> None:
        response = await request(make_app(tmp_path / "results"), "GET", "/api/evals")
        assert response.status_code == 200
        assert response.json() == []

    async def test_a_folder_it_cannot_read_answers_the_error_envelope(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The page shows the envelope's message; an empty list would claim no runs."""

        def denied(results_dir: Path) -> list[Any]:
            raise PermissionError(13, "Permission denied", str(results_dir))

        monkeypatch.setattr(evals_routes, "list_runs", denied)
        response = await request(make_app(tmp_path), "GET", "/api/evals")
        assert response.status_code == 500
        error = response.json()["error"]
        assert error["code"] == "internal_error"
        assert "Permission denied" in error["message"]


class TestContract:
    def test_the_folder_defaults_to_where_the_evals_save(self) -> None:
        assert get_results_dir() == RESULTS_DIR == Path("data/eval/results")

    def test_the_route_is_tagged_and_typed(self) -> None:
        operation = create_app().openapi()["paths"]["/api/evals"]["get"]
        assert operation["tags"] == ["evals"]
        schema = operation["responses"]["200"]["content"]["application/json"]["schema"]
        assert schema["items"] == {"$ref": "#/components/schemas/EvalRunOut"}
