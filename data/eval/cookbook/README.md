# Cookbook retrieval dataset

The evaluation dataset of Anthropic's Contextual Retrieval cookbook, vendored
for `main.py eval cookbook` (loaded by `varagity/eval/cookbook.py`). The two
data files and `LICENSE` are byte-identical copies of the upstream files.
Of the tracked files, only this README is written here, and none of them is
edited by hand.

`eval cookbook` also keeps its blurb cache in this folder, under `blurbs/`:
one file per LLM and prompt, holding the situating blurb that model wrote for
each chunk. The subfolder is gitignored. It is one machine's LLM output, not
part of the dataset, and the runbook (`golden-docs/runbook.md`, "The cookbook
eval") says how to regenerate it and how to keep it.

## Source

- Repository: <https://github.com/anthropics/claude-cookbooks>
- Commit: `ed9b068f77bcd4d663bfc2bc564ad132c7b7d85d`
- Path: `capabilities/contextual-embeddings/data/`

| File | Bytes | sha256 | git blob |
|---|---|---|---|
| `codebase_chunks.json` | 1,126,046 | `70dbed1cb8a90a107b23742b1537051346860f841ec8b03734c1298fa4a34d46` | `af149f483bd2ed017c700783636fff8978c2a5f6` |
| `evaluation_set.jsonl` | 3,571,229 | `7186e2bed15547a2ed178134876b29e4abb206bf0394facbe61d58bf835ee073` | `335771515a6458f447df6c14d6adbfeafd5b860e` |

Each file was fetched with `curl` from
`https://raw.githubusercontent.com/anthropics/claude-cookbooks/<commit>/capabilities/contextual-embeddings/data/<file>`.
To check a copy, from the repo root:

```bash
sha256sum data/eval/cookbook/codebase_chunks.json data/eval/cookbook/evaluation_set.jsonl
git hash-object data/eval/cookbook/codebase_chunks.json data/eval/cookbook/evaluation_set.jsonl
```

`tests/unit/test_eval_cookbook.py` pins both sha256s. The files must stay as
published (`codebase_chunks.json` ends without a newline, and both are over the
500 KB limit), so the `trailing-whitespace`, `end-of-file-fixer` and
`check-added-large-files` pre-commit hooks skip this folder. Both images leave
it out too (`.dockerignore`): evals run from the host.

## What the files hold

- `codebase_chunks.json` holds 90 source files from nine open-source
  projects, already split into 737 chunks. Each document has a label
  (`doc_id`, `doc_1` to `doc_90`), an `original_uuid`, its whole `content`,
  and its `chunks`: a `chunk_id` (`doc_81_chunk_0`), an `original_index` that
  counts from 0 within the document, and the chunk's `content`. A document's
  chunks concatenate back to its content.
- `evaluation_set.jsonl` holds 248 questions, one JSON object per line. The
  chunks that answer a question are its `golden_chunk_uuids`: pairs of
  `[original_uuid, original_index]`. There are 306 pairs over 212 distinct
  chunks, and every pair names a chunk in `codebase_chunks.json`. Two
  question texts appear twice, each time with a different golden document.

Five groups of `chunk_0` license headers repeat word for word across files of
one project, and nine golden chunks are among them. The eval scores a hit by
chunk identity, never by text, and lists those nine in each results file as
`ambiguous_golden`.

## Licenses

The cookbook repository is MIT-licensed. `LICENSE` in this folder is its
notice, verbatim, from the commit above. The repository gives its data folder
no license or provenance note of its own.

The documents are source files of the projects below, which keep their own
licenses. The answer key names each document's project and path in its rows'
`meta.repo_name` and `meta.relative_path`.

| Documents | Project | License |
|---|---|---|
| `doc_1` to `doc_10` | [AFLplusplus/LibAFL](https://github.com/AFLplusplus/LibAFL) | MIT OR Apache-2.0 |
| `doc_11` to `doc_20` | [Ciphey/Ciphey](https://github.com/bee-san/Ciphey) | MIT (Copyright 2020 Brandon Skerritt) |
| `doc_21` to `doc_30` | [ClickHouse/clickhouse-cpp](https://github.com/ClickHouse/clickhouse-cpp) | Apache-2.0; `doc_25` is vendored googletest, BSD-3-Clause |
| `doc_31` to `doc_40` | [GoogleContainerTools/jib](https://github.com/GoogleContainerTools/jib) | Apache-2.0 |
| `doc_41` to `doc_50` | [Password4j/password4j](https://github.com/Password4j/password4j) | Apache-2.0 |
| `doc_51` to `doc_60` | [WasmEdge/WasmEdge](https://github.com/WasmEdge/WasmEdge) | Apache-2.0 |
| `doc_61` to `doc_70` | [alacritty/alacritty](https://github.com/alacritty/alacritty) | Apache-2.0 |
| `doc_71` to `doc_80` | [apache/flink-ml](https://github.com/apache/flink-ml) | Apache-2.0, with a NOTICE file |
| `doc_81` to `doc_90` | [apache/logging-log4cxx](https://github.com/apache/logging-log4cxx) | Apache-2.0, with a NOTICE file |

Where a source file carries a license or copyright header, the header is part
of the document's text and is kept as it is.
