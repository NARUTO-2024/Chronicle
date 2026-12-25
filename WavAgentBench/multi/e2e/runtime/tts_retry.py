"""TTS HTTP retry policy copied from the single-task Gander runtime (20261120)."""
import asyncio
import httpx


async def synthesize_with_retry(http, endpoint, request, audit, sleep=asyncio.sleep):
    """Three HTTP attempts total; keep request identical and retain failures."""
    for attempt in range(1, 4):
        try:
            response = await http.post(endpoint + '/synthesize', json=request)
            response.raise_for_status()
            result = response.json()
            if result.get('status') != 'ok' or not result.get('frames', 0):
                raise ValueError('Malformed TTS success receipt')
            audit({'attempt': attempt, 'status': 'ok'})
            return result
        except (httpx.HTTPStatusError, httpx.TransportError) as error:
            status = error.response.status_code if isinstance(error, httpx.HTTPStatusError) else None
            retryable = status is None or status in (408, 429) or status >= 500
            will_retry = retryable and attempt < 3
            audit({'attempt': attempt, 'status': 'failed', 'error_type': type(error).__name__,
                   'http_status': status, 'will_retry': will_retry,
                   'response_body': error.response.text[:2000] if status is not None else None,
                   'text_and_voice_unchanged': True})
            if not will_retry:
                raise
            await sleep(2 ** attempt)
