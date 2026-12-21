"""Write safe structured log events for claim-tool calls."""

import json
import logging

logger = logging.getLogger("knowledgehub.tools")
logger.setLevel(logging.INFO)
logger.propagate = False

if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)


def log_tool_call(name, arguments, status, duration_ms, error_code=None):
    logger.info(json.dumps({
        "event": "tool_call",
        "tool_name": name,
        "arguments": arguments,
        "status": status,
        "duration_ms": round(duration_ms, 2),
        "error_code": error_code,
    }, sort_keys=True))
