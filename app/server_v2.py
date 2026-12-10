"""Web server: static pages and the scientific API (no neural network, no torch).

Run:  python -m uvicorn app.server_v2:app --port 8000
"""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

from app.api_v2 import router  # noqa: E402

STATIC = REPO / "app" / "static"
app = FastAPI(title="Crater2Impactor",
              description="Impactor Parameter Estimation from Lunar Impact Craters. Explicit-prior Bayesian inference of impactor properties from lunar craters and basins.")
app.include_router(router)
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")


def _page(name: str):
    # pages are revalidated on every visit so a new release shows at once; assets carry a version query instead
    def handler() -> FileResponse:
        return FileResponse(STATIC / name, headers={"Cache-Control": "no-cache"})
    return handler


for route, page in (("/", "index.html"), ("/explorer", "forward.html"), ("/forward", "forward.html"),
                    ("/model", "model.html"), ("/about", "about.html"), ("/feedback", "feedback.html")):
    # HEAD as well as GET: link checkers and some crawlers probe pages with HEAD
    app.add_api_route(route, _page(page), methods=["GET", "HEAD"], include_in_schema=False)


@app.api_route("/favicon.ico", methods=["GET", "HEAD"], include_in_schema=False)
def favicon() -> FileResponse:
    return FileResponse(STATIC / "favicon.ico")
