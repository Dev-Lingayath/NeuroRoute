""""streamlit run app.py" must start the Streamlit page.

Before running a script, Streamlit scans its source for an assignment such as
``api = FastAPI(...)``. If it finds one, it serves the file as a web API and
never starts the page. app.py also holds the local API, so that scan must find
nothing. Streamlit's AppTest skips this step, so the other tests cannot see it.
"""
from __future__ import annotations

from pathlib import Path

from streamlit.web.server.app_discovery import discover_asgi_app

APP = Path(__file__).resolve().parent.parent / "app.py"


def test_streamlit_run_does_not_treat_app_as_a_web_api():
    found = discover_asgi_app(APP)
    assert not found.is_asgi_app, (
        f"'streamlit run' would serve {found.import_string} as a web API "
        "instead of the Streamlit page")


def test_the_scan_used_above_still_detects_an_api(tmp_path):
    """Control: without this, a changed Streamlit could pass the test above
    by detecting nothing at all."""
    sample = tmp_path / "sample.py"
    sample.write_text("def make():\n"
                      "    from fastapi import FastAPI\n"
                      "    api = FastAPI()\n"
                      "    return api\n", encoding="utf-8")
    assert discover_asgi_app(sample).is_asgi_app
