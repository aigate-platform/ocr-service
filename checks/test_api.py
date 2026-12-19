from io import BytesIO
from threading import Event
from time import sleep

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from ocr.api import create_app
from ocr.engine import format_result
from checks.identity import ACCESS, token

URL = "/internal/v1/ocr/recognize"
IDS = {"file_id": "file", "job_id": "job"}
HEADERS = {"X-Trace-Id": "trace", "Authorization": "Bearer " + token()}


def png(size=(20, 10)):
    stream = BytesIO()
    Image.new("RGB", size, "white").save(stream, "PNG")
    return stream.getvalue()


def send(client, data=IDS, image=png(), headers=HEADERS):
    return client.post(URL, files={"image": ("test.pdf", image, "application/pdf")},
                       data=data, headers=headers)


def unexpected(*args):
    pytest.fail("Invalid request reached the model")


@pytest.fixture
def client():
    with TestClient(create_app(ACCESS, loader=lambda: unexpected)) as c:
        yield c


@pytest.mark.parametrize("data", [
    {}, {"job_id": "x"}, {"file_id": "x"}, IDS | {"file_id": " "}, IDS | {"job_id": ""},
    IDS | {"page": "0"}, IDS | {"page": "-2"}, IDS | {"page": "2.0"}, IDS | {"page": ""},
])
def test_fields(client, data):
    response = send(client, data=data)
    assert response.status_code == 400
    assert response.json()["trace_id"] == "trace"


def test_invalid_request(client):
    assert send(client, headers={"Authorization": HEADERS["Authorization"]}).status_code == 400
    assert client.post(URL, data=IDS, headers=HEADERS).status_code == 400
    assert client.post(URL, files={"wrong": png()}, data=IDS, headers=HEADERS).status_code == 400
    assert send(client, image=b"%PDF-1.6").status_code == 422
    assert send(client, image=png()[:45]).status_code == 422
    assert send(client, image=png((5001, 5000))).status_code == 413


@pytest.mark.parametrize("bearer, status", [
    ("", 401), ("bad", 401), (token(exp=0), 401), (token(iss="other"), 401),
    (token(aud="other"), 401), (token(sub="other"), 403), (token(scope="other"), 403),
])
def test_access(client, bearer, status):
    response = send(client, headers=HEADERS | {"Authorization": f"Bearer {bearer}"})
    assert response.status_code == status
    assert set(response.json()) == {"code", "message", "trace_id"}


def test_result():
    polygon = [[1, 1], [10, 1], [10, 5], [1, 5]]

    def model(image, page):
        assert image.size == (20, 10)
        return format_result({"rec_texts": ["Тест", "Test"], "rec_polys": [polygon] * 2}, page)

    app = create_app(ACCESS, loader=lambda: model)
    with TestClient(app) as client:
        assert client.get("/ready").json() == {"ready": True}
        result = send(client, data=IDS | {"page": "2"}).json()
        assert result["text"] == "Тест\nTest"
        assert result["segments"][0]["locator"] == {"page": 2, "polygon": polygon}
        assert "page" not in send(client).json()["segments"][0]["locator"]


def test_engine_failure():
    def broken(*args):
        raise RuntimeError("sensitive content")

    with TestClient(create_app(ACCESS, loader=lambda: broken)) as service:
        response = send(service)
        assert response.status_code == 503
        assert "sensitive" not in response.text


def test_timeout_retains_capacity():
    finish = Event()

    def slow(*args):
        finish.wait(timeout=2)
        return {"text": ""}

    with TestClient(create_app(ACCESS, timeout=0.1, loader=lambda: slow)) as client:
        assert send(client).status_code == 504
        assert send(client).status_code == 429
        finish.set()
        for _ in range(50):
            sleep(0.01)
            response = send(client)
            if response.status_code == 200:
                break
        assert response.json() == {"text": ""}
