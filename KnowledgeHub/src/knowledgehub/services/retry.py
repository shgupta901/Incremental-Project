import time

import httpx


def transient(error):
    cause = error.__cause__ or error
    code = getattr(cause, "code", None) or getattr(cause, "status_code", None)
    return isinstance(cause, (TimeoutError, httpx.TransportError)) or code in (408, 429, 500, 502, 503, 504)


def invoke(call, *args, **kwargs):
    for attempt in range(3):
        try:
            return call(*args, **kwargs)
        except Exception as error:
            if attempt == 2 or not transient(error):
                raise
            time.sleep(0.5 * (attempt + 1))
