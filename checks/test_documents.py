from time import perf_counter

import httpx
import pytest

from checks.documents import FileWorker, Q2_TIMEOUT, pdf, scan


@pytest.mark.parametrize("status", [403, 429, 503, 504])
def test_required_page_failure_stops_document(status):
    calls = []

    def serve(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(200, json={"text": "first"}, headers={"Server-Timing": "ocr;dur=1"})
        return httpx.Response(status)

    document = pdf([scan("one"), scan("two"), scan("three")])
    with httpx.Client(transport=httpx.MockTransport(serve), base_url="https://ocr") as client:
        worker = FileWorker(client)
        with pytest.raises(httpx.HTTPStatusError):
            worker.extract("pdf", document, perf_counter())
        assert not worker.meta
        assert len(calls) == 2


def test_expired_job():
    with pytest.raises(TimeoutError):
        FileWorker(None).extract("file", b"data", perf_counter() - Q2_TIMEOUT)
