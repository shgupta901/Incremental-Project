import json
import logging
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from knowledgehub.api.routes import claims, knowledge, reviews

app = FastAPI(title="KnowledgeHub")
app.include_router(knowledge.router)
app.include_router(claims.router)
app.include_router(reviews.router)
log = logging.getLogger("uvicorn.error")


@app.middleware("http")
async def track_request(request, call_next):
    request_id = uuid4().hex
    start = perf_counter()
    try:
        response = await call_next(request)
    except Exception as error:
        log.error(json.dumps({"request_id": request_id, "error": type(error).__name__}))
        response = JSONResponse({"detail": "Request failed. Check local configuration or provider.",
                                "request_id": request_id}, status_code=503)
    elapsed = round((perf_counter() - start) * 1000)
    log.info(json.dumps({"request_id": request_id, "path": request.url.path,
                         "status": response.status_code, "latency_ms": elapsed}))
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Latency-Ms"] = str(elapsed)
    return response


@app.get("/health")
def health():
    return {"status": "ok"}
