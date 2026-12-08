"""Unit tests for the eval routes: the saved runs behind ``/evals``.

The folder is a ``tmp_path`` swapped in through the ``get_results_dir``
dependency; the run files are the documents ``test_cli_eval.py`` builds,
saved as the evals save them.
"""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from tests.unit.test_cli_eval import chat_doc, cookbook_doc, graph_doc, matrix_doc, ocr_doc
from tests.unit.test_eval_runs import (
    COOKBOOK_RUN,
    LOOPS,
    NO_CHART_K,
    OUT_OF_RANGE_TIMESTAMPS,
    SURROGATES_THE_ROW_SHOWS,
    UNHASHABLE_KINDS,
    UNSENDABLE_BEYOND_THE_ROW,
    nested_run,
    stamped,
    with_k_values,
    write_loops,
    write_run,
)
from varagity.api.deps import get_results_dir
from varagity.api.main import create_app
from varagity.api.routes import evals as evals_routes
from varagity.eval.evaluate import RESULTS_DIR
from varagity.eval.runs import RunUnreadableError, load_run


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

    @pytest.mark.parametrize("kind", UNHASHABLE_KINDS)
    async def test_a_run_whose_kind_is_no_string_lists_as_unknown(
        self, tmp_path: Path, kind: Any
    ) -> None:
        """Not a 500: one odd file would leave the page with no list at all."""
        name = "20261204T000000Z-matrix"
        path = write_run(tmp_path, name, {**matrix_doc(), "kind": kind})
        write_run(tmp_path, COOKBOOK_RUN, stamped(cookbook_doc(), COOKBOOK_RUN))

        response = await request(make_app(tmp_path), "GET", "/api/evals")

        assert response.status_code == 200
        listed = response.json()
        assert [run["name"] for run in listed] == [name, COOKBOOK_RUN]
        assert listed[0] == {
            "name": name,
            "kind": "unknown",
            "timestamp": "2026-12-04T00:00:00Z",
            "corpus": None,
            "n_queries": 11,
            "chartable": False,
            "size_bytes": path.stat().st_size,
        }

    @pytest.mark.parametrize("k_values", NO_CHART_K)
    async def test_a_run_whose_k_values_hold_no_k_the_page_reads_is_not_chartable(
        self, tmp_path: Path, k_values: Any
    ) -> None:
        """So the page badges it table only, offers no comparison, and bare /evals skips it."""
        name = "20261204T000000Z-cookbook"
        write_run(tmp_path, name, with_k_values(stamped(cookbook_doc(), name), k_values))
        write_run(tmp_path, COOKBOOK_RUN, stamped(cookbook_doc(), COOKBOOK_RUN))
        app = make_app(tmp_path)

        response = await request(app, "GET", "/api/evals")

        assert response.status_code == 200
        assert [(run["name"], run["kind"], run["chartable"]) for run in response.json()] == [
            (name, "cookbook_retrieval", False),
            (COOKBOOK_RUN, "cookbook_retrieval", True),
        ]
        opened = await request(app, "GET", f"/api/evals/{name}")
        assert opened.status_code == 200
        assert opened.json()["run"]["chartable"] is False

    @pytest.mark.parametrize("timestamp", OUT_OF_RANGE_TIMESTAMPS)
    async def test_a_run_whose_timestamp_has_no_moment_in_utc_lists_at_its_names_stamp(
        self, tmp_path: Path, timestamp: str
    ) -> None:
        """Not a 500: one odd file would leave the page with no list at all."""
        name = "20261204T080000Z-chat"
        write_run(tmp_path, name, {**chat_doc(), "timestamp": timestamp})
        write_run(tmp_path, COOKBOOK_RUN, stamped(cookbook_doc(), COOKBOOK_RUN))

        response = await request(make_app(tmp_path), "GET", "/api/evals")

        assert response.status_code == 200
        assert [(run["name"], run["timestamp"]) for run in response.json()] == [
            (name, "2026-12-04T08:00:00Z"),
            (COOKBOOK_RUN, "2026-12-03T22:40:04.430108Z"),
        ]

    @pytest.mark.parametrize("content", SURROGATES_THE_ROW_SHOWS)
    async def test_a_lone_surrogate_in_what_the_row_shows_lists_as_unreadable(
        self, tmp_path: Path, content: bytes
    ) -> None:
        """Not a 500: one row the response can't carry would leave the page with no list at all."""
        name = "20261204T000000Z-matrix"
        (tmp_path / f"{name}.json").write_bytes(content)
        write_run(tmp_path, COOKBOOK_RUN, stamped(cookbook_doc(), COOKBOOK_RUN))
        app = make_app(tmp_path)

        response = await request(app, "GET", "/api/evals")

        assert response.status_code == 200
        listed = response.json()
        assert [run["name"] for run in listed] == [name, COOKBOOK_RUN]
        assert listed[0] == {
            "name": name,
            "kind": "unreadable",
            "timestamp": "2026-12-04T00:00:00Z",
            "corpus": None,
            "n_queries": None,
            "chartable": False,
            "size_bytes": len(content),
        }
        assert listed[1]["kind"] == "cookbook_retrieval"
        opened = await request(app, "GET", f"/api/evals/{name}")
        assert opened.status_code == 422
        assert opened.json()["error"]["code"] == "eval_run_unreadable"

    async def test_a_symlink_loop_does_not_list_but_the_runs_beside_it_do(
        self, tmp_path: Path
    ) -> None:
        """Not a 500: one looping link would leave the page with no list at all."""
        write_run(tmp_path, COOKBOOK_RUN, stamped(cookbook_doc(), COOKBOOK_RUN))
        write_loops(tmp_path)

        response = await request(make_app(tmp_path), "GET", "/api/evals")

        assert response.status_code == 200
        assert [run["name"] for run in response.json()] == [COOKBOOK_RUN]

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


class TestGetEvalRun:
    async def test_returns_the_row_the_list_shows_and_the_file_as_written(
        self, tmp_path: Path
    ) -> None:
        document = stamped(cookbook_doc(), COOKBOOK_RUN)
        path = write_run(tmp_path, COOKBOOK_RUN, document)
        app = make_app(tmp_path)

        response = await request(app, "GET", f"/api/evals/{COOKBOOK_RUN}")

        assert response.status_code == 200
        body = response.json()
        assert body["document"] == document
        assert body["run"] == (await request(app, "GET", "/api/evals")).json()[0]
        assert body["run"]["size_bytes"] == path.stat().st_size
        assert body["run"]["chartable"] is True

    @pytest.mark.parametrize(
        ("name", "document"),
        [
            ("20261202T195022Z-matrix", matrix_doc()),
            ("20260719T081214Z-chat", chat_doc()),
            ("20260711T172924Z-ocr", ocr_doc()),
            ("20260803T142803Z-graph", graph_doc()),
        ],
    )
    async def test_every_kind_opens_whole(
        self, tmp_path: Path, name: str, document: dict[str, Any]
    ) -> None:
        write_run(tmp_path, name, document)
        response = await request(make_app(tmp_path), "GET", f"/api/evals/{name}")
        assert response.status_code == 200
        assert response.json()["document"] == document
        assert response.json()["run"]["kind"] == document["kind"]

    @pytest.mark.parametrize("kind", UNHASHABLE_KINDS)
    async def test_a_run_whose_kind_is_no_string_opens_whole_as_unknown(
        self, tmp_path: Path, kind: Any
    ) -> None:
        """As any run the page can't chart opens: whole, under the row the list shows."""
        name = "20261204T000000Z-matrix"
        document = {**matrix_doc(), "kind": kind}
        write_run(tmp_path, name, document)
        app = make_app(tmp_path)

        response = await request(app, "GET", f"/api/evals/{name}")

        assert response.status_code == 200
        body = response.json()
        assert body["document"] == document
        assert body["run"] == (await request(app, "GET", "/api/evals")).json()[0]
        assert body["run"]["kind"] == "unknown"
        assert body["run"]["chartable"] is False

    @pytest.mark.parametrize("timestamp", OUT_OF_RANGE_TIMESTAMPS)
    async def test_a_run_whose_timestamp_has_no_moment_in_utc_opens_whole(
        self, tmp_path: Path, timestamp: str
    ) -> None:
        """Under the row the list shows, at its name's stamp; the file still as written."""
        document = {**cookbook_doc(), "timestamp": timestamp}
        write_run(tmp_path, COOKBOOK_RUN, document)
        app = make_app(tmp_path)

        response = await request(app, "GET", f"/api/evals/{COOKBOOK_RUN}")

        assert response.status_code == 200
        body = response.json()
        assert body["document"] == document
        assert body["run"] == (await request(app, "GET", "/api/evals")).json()[0]
        assert body["run"]["timestamp"] == "2026-12-03T22:40:04Z"
        assert body["run"]["chartable"] is True

    @pytest.mark.parametrize(
        "run",
        [
            "secrets",
            ".env",
            f"{COOKBOOK_RUN}.json",  # the file's name, not the run's
            "20261203T224005Z-cookbook",  # shaped like a run, never saved
            "20261399T999999Z-matrix",  # stamp-shaped, but no such moment
        ],
    )
    async def test_a_name_that_is_no_saved_run_is_a_structured_404(
        self, tmp_path: Path, run: str
    ) -> None:
        write_run(tmp_path, COOKBOOK_RUN, stamped(cookbook_doc(), COOKBOOK_RUN))
        (tmp_path / "secrets.json").write_text('{"token": "s3cret"}', encoding="utf-8")

        response = await request(make_app(tmp_path), "GET", f"/api/evals/{run}")

        assert response.status_code == 404
        error = response.json()["error"]
        assert error["code"] == "eval_run_not_found"
        assert repr(run) in error["message"]
        assert "s3cret" not in response.text

    @pytest.mark.parametrize("path", ["/api/evals/../secrets", "/api/evals/..%2Fsecrets"])
    async def test_a_path_escaping_the_folder_never_reaches_a_file(
        self, tmp_path: Path, path: str
    ) -> None:
        """★ Containment: a "../" never makes it to the route at all."""
        results_dir = tmp_path / "results"
        write_run(results_dir, COOKBOOK_RUN, {"kind": "cookbook_retrieval"})
        (tmp_path / "secrets.json").write_text('{"token": "s3cret"}', encoding="utf-8")

        response = await request(make_app(results_dir), "GET", path)

        assert response.status_code == 404
        assert "s3cret" not in response.text

    async def test_a_symlink_out_of_the_folder_is_not_found(self, tmp_path: Path) -> None:
        results_dir = tmp_path / "results"
        results_dir.mkdir()
        outside = write_run(tmp_path, "20261203T224004Z-elsewhere", {"token": "s3cret"})
        (results_dir / f"{COOKBOOK_RUN}.json").symlink_to(outside)

        response = await request(make_app(results_dir), "GET", f"/api/evals/{COOKBOOK_RUN}")

        assert response.status_code == 404
        assert response.json()["error"]["code"] == "eval_run_not_found"
        assert "s3cret" not in response.text

    @pytest.mark.parametrize("run", sorted(LOOPS))
    async def test_a_symlink_loop_is_not_found(self, tmp_path: Path, run: str) -> None:
        """Not a 500: a link that never reaches a file is no saved run."""
        write_run(tmp_path, COOKBOOK_RUN, stamped(cookbook_doc(), COOKBOOK_RUN))
        write_loops(tmp_path)

        response = await request(make_app(tmp_path), "GET", f"/api/evals/{run}")

        assert response.status_code == 404
        error = response.json()["error"]
        assert error["code"] == "eval_run_not_found"
        assert repr(run) in error["message"]

    async def test_a_missing_folder_holds_no_run(self, tmp_path: Path) -> None:
        response = await request(
            make_app(tmp_path / "results"), "GET", f"/api/evals/{COOKBOOK_RUN}"
        )
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "eval_run_not_found"

    async def test_a_half_written_run_is_a_422_and_still_lists(self, tmp_path: Path) -> None:
        name = "20261203T230000Z-cookbook"
        full = json.dumps(stamped(cookbook_doc(), name), indent=2)
        (tmp_path / f"{name}.json").write_text(full[:100], encoding="utf-8")
        app = make_app(tmp_path)

        response = await request(app, "GET", f"/api/evals/{name}")

        assert response.status_code == 422
        error = response.json()["error"]
        assert error["code"] == "eval_run_unreadable"
        assert repr(name) in error["message"]
        listed = (await request(app, "GET", "/api/evals")).json()
        assert [(run["name"], run["kind"]) for run in listed] == [(name, "unreadable")]

    @pytest.mark.parametrize("content", UNSENDABLE_BEYOND_THE_ROW)
    async def test_a_document_the_response_cant_carry_is_a_422_and_lists_as_unreadable(
        self, tmp_path: Path, content: bytes
    ) -> None:
        """Not a 500, though its row alone could be sent: a surrogate beyond it, or nesting."""
        (tmp_path / f"{COOKBOOK_RUN}.json").write_bytes(content)
        app = make_app(tmp_path)

        response = await request(app, "GET", f"/api/evals/{COOKBOOK_RUN}")

        assert response.status_code == 422
        error = response.json()["error"]
        assert error["code"] == "eval_run_unreadable"
        assert repr(COOKBOOK_RUN) in error["message"]
        listed = await request(app, "GET", "/api/evals")
        assert listed.status_code == 200
        assert [(run["name"], run["kind"], run["chartable"]) for run in listed.json()] == [
            (COOKBOOK_RUN, "unreadable", False)
        ]

    async def test_a_run_opens_and_lists_exactly_as_deep_as_the_response_can_carry(
        self, tmp_path: Path
    ) -> None:
        """The check is the response's own serializer: no depth is a 500, none refused early.

        The list draws the line at the same level: a run lists as unreadable exactly when it
        won't open.
        """
        path = tmp_path / f"{COOKBOOK_RUN}.json"
        deepest = 0
        for levels in range(1, 1000):
            path.write_bytes(nested_run(levels))
            try:
                load_run(path)
            except RunUnreadableError:
                break
            deepest = levels
        app = make_app(tmp_path)

        path.write_bytes(nested_run(deepest))
        assert (await request(app, "GET", f"/api/evals/{COOKBOOK_RUN}")).status_code == 200
        listed = (await request(app, "GET", "/api/evals")).json()
        assert [run["kind"] for run in listed] == ["retrieval_matrix"]
        path.write_bytes(nested_run(deepest + 1))
        assert (await request(app, "GET", f"/api/evals/{COOKBOOK_RUN}")).status_code == 422
        listed = (await request(app, "GET", "/api/evals")).json()
        assert [run["kind"] for run in listed] == ["unreadable"]

    async def test_a_run_removed_after_it_was_found_is_not_found(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        write_run(tmp_path, COOKBOOK_RUN, stamped(cookbook_doc(), COOKBOOK_RUN))

        def gone(path: Path) -> dict[str, Any]:
            raise FileNotFoundError(2, "No such file or directory", str(path))

        monkeypatch.setattr(evals_routes, "load_run", gone)
        response = await request(make_app(tmp_path), "GET", f"/api/evals/{COOKBOOK_RUN}")
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "eval_run_not_found"

    async def test_a_run_it_cannot_read_answers_the_error_envelope(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Not a 404: the run is there, and saying otherwise would be a lie."""
        write_run(tmp_path, COOKBOOK_RUN, stamped(cookbook_doc(), COOKBOOK_RUN))

        def denied(path: Path) -> dict[str, Any]:
            raise PermissionError(13, "Permission denied", str(path))

        monkeypatch.setattr(evals_routes, "load_run", denied)
        response = await request(make_app(tmp_path), "GET", f"/api/evals/{COOKBOOK_RUN}")
        assert response.status_code == 500
        error = response.json()["error"]
        assert error["code"] == "internal_error"
        assert "Permission denied" in error["message"]

    async def test_a_number_json_cannot_carry_reads_as_null(self, tmp_path: Path) -> None:
        """Python's json writes NaN and Infinity; the wire can't carry them."""
        path = tmp_path / f"{COOKBOOK_RUN}.json"
        path.write_text(
            '{"kind": "cookbook_retrieval", "configs": {"semantic_contextual": '
            '{"recall": {"5": NaN}, "pass": {"5": Infinity}}}}\n',
            encoding="utf-8",
        )

        response = await request(make_app(tmp_path), "GET", f"/api/evals/{COOKBOOK_RUN}")

        assert response.status_code == 200
        config = response.json()["document"]["configs"]["semantic_contextual"]
        assert config == {"recall": {"5": None}, "pass": {"5": None}}


class TestContract:
    def test_the_folder_defaults_to_where_the_evals_save(self) -> None:
        assert get_results_dir() == RESULTS_DIR == Path("data/eval/results")

    def test_the_route_is_tagged_and_typed(self) -> None:
        operation = create_app().openapi()["paths"]["/api/evals"]["get"]
        assert operation["tags"] == ["evals"]
        schema = operation["responses"]["200"]["content"]["application/json"]["schema"]
        assert schema["items"] == {"$ref": "#/components/schemas/EvalRunOut"}

    def test_the_detail_route_is_tagged_typed_and_declares_its_errors(self) -> None:
        operation = create_app().openapi()["paths"]["/api/evals/{run}"]["get"]
        assert operation["tags"] == ["evals"]
        responses = operation["responses"]
        assert responses["200"]["content"]["application/json"]["schema"] == {
            "$ref": "#/components/schemas/EvalRunResponse"
        }
        for status in ("404", "422"):
            assert responses[status]["content"]["application/json"]["schema"] == {
                "$ref": "#/components/schemas/ErrorResponse"
            }
