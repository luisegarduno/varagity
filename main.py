"""Varagity entrypoint — delegates to ``varagity.cli.app.run``.

Kept thin: parsing, dispatch, and rendering live in the
``varagity.cli`` package so they are importable and testable.
"""

from varagity.cli.app import run

if __name__ == "__main__":
    raise SystemExit(run())
