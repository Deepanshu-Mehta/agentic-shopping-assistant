import logging
import time
import uuid

from fastapi import Request

logger = logging.getLogger("api.requests")


async def log_requests(request: Request, call_next):
    request.state.request_id = uuid.uuid4().hex
    start = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - start) * 1000
    logger.info("[%s] %s %s -> %s (%.0f ms)", request.state.request_id, request.method, request.url.path, response.status_code, ms)
    return response
