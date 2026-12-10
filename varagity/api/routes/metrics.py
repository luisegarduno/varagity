"""``GET /metrics`` — the Prometheus scrape target.

A plain route rather than a mounted ``make_asgi_app()``: mounting
307-redirects the bare ``/metrics`` path (Starlette mount semantics), and
``generate_latest`` over the default registry is exactly what that ASGI
app serves anyway. One uvicorn worker means one registry, so no
multiprocess registry is needed.

``settings.METRICS_ENABLED`` gates inclusion of this router at app build
time, so disabling metrics turns the endpoint into a structured 404.
"""

from fastapi import APIRouter, Response
from prometheus_client import CONTENT_TYPE_LATEST, REGISTRY, generate_latest

router = APIRouter(tags=["observability"])


@router.get("/metrics")
def metrics() -> Response:
    """Expose the metric catalog for a Prometheus scrape."""
    return Response(content=generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)
