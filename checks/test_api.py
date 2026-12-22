from io import BytesIO
from threading import Event
from time import sleep

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from ocr.api import create_app
from ocr.engine import format_result
from checks.identity import ACCESS, token
from checks.documents import OCR_URL
from checks.ml07 import ERROR, MULTIPART, SUCCESS, cases, check_error

IDS = {"file_id": "file", "job_id": "job"}
HEADERS = {"X-Trace-Id": "trace", "Authorization": "Bearer " + token()}


def png(size=(20, 10)):
    stream = BytesIO()
    Image.new("RGB", size, "white").save(stream, "PNG")
    return stream.getvalue()


def send(client, data=IDS, image=png(), headers=HEADERS):
    return client.post(OCR_URL, files={"image": ("test.pdf", image, "application/pdf")},
                       data=data, headers=headers)


def unexpected(*args):
    pytest.fail("Invalid request reached the model")


@pytest.fixture
def client():
    with TestClient(create_app(ACCESS, loader=lambda: unexpected)) as c:
        yield c


@pytest.mark.parametrize("data", [
    {}, {"file_id": "x"}, IDS | {"file_id": " "}, IDS | {"page": "-2"},
    IDS | {"page": "2.0"}, IDS | {"page": ""}, IDS | {"extra": "value"},
])
def test_fields(client, data):
    check_error(send(client, data=data), 400)


@pytest.mark.parametrize("case", cases("invalid_requests"), ids=lambda item: item["case"])
def test_invalid_ml07_request(client, case):
    assert not MULTIPART.is_valid(case["fields"] | {"image": "binary"})
    check_error(send(client, data=case["fields"]), case["expected_http_status"])


def test_openapi_examples():
    for case in cases("valid_requests"):
        MULTIPART.validate(case["fields"] | {"image": "binary"})
    for case in cases("valid_responses"):
        SUCCESS.validate(case["body"])
    for case in cases("invalid_responses"):
        assert not SUCCESS.is_valid(case["body"]), case["case"]
    for case in cases("error_responses"):
        ERROR.validate(case["body"])


def test_invalid_request(client):
    assert send(client, headers={"Authorization": HEADERS["Authorization"]}).status_code == 400
    assert client.post(OCR_URL, data=IDS, headers=HEADERS).status_code == 400
    assert client.post(OCR_URL, files={"wrong": png()}, data=IDS, headers=HEADERS).status_code == 400
    check_error(send(client, image=b"%PDF-1.6"), 422)
    check_error(send(client, image=png()[:45]), 422)
    check_error(send(client, image=png((5001, 5000))), 413)


@pytest.mark.parametrize("bearer, status", [
    ("", 401), ("bad", 401), (token(exp=0), 401), (token(iss="other"), 401),
    (token(aud="other"), 401), (token(sub="other"), 403), (token(scope="other"), 403),
])
def test_access(client, bearer, status):
    response = send(client, headers=HEADERS | {"Authorization": f"Bearer {bearer}"})
    check_error(response, status)


def test_result():
    def model(image, page):
        assert image.size == (20, 10)
        return format_result({"rec_texts": ["Тест", "  ", "Test"]}, page)

    app = create_app(ACCESS, loader=lambda: model)
    with TestClient(app) as client:
        assert client.get("/ready").json() == {"ready": True}
        result = send(client, data=IDS | {"page": "2"}).json()
        SUCCESS.validate(result)
        assert result["text"] == "Тест\nTest"
        assert result["segments"] == [
            {"text": "Тест", "locator": {"page": 2, "start_char": 0, "end_char": 4}},
            {"text": "Test", "locator": {"page": 2, "start_char": 5, "end_char": 9}},
        ]
        assert "page" not in send(client).json()["segments"][0]["locator"]


def test_blank_page():
    assert format_result({"rec_texts": []}, 1) == {"text": "", "segments": []}


def test_engine_failure():
    def broken(*args):
        raise RuntimeError("sensitive content")

    with TestClient(create_app(ACCESS, loader=lambda: broken)) as service:
        response = send(service)
        check_error(response, 503)
        assert "sensitive" not in response.text


def test_timeout_retains_capacity():
    finish = Event()

    def slow(*args):
        finish.wait(timeout=2)
        return format_result({"rec_texts": []}, None)

    with TestClient(create_app(ACCESS, timeout=0.1, loader=lambda: slow)) as client:
        check_error(send(client), 504)
        check_error(send(client), 429)
        finish.set()
        for _ in range(50):
            sleep(0.01)
            response = send(client)
            if response.status_code == 200:
                break
        assert response.json() == {"text": "", "segments": []}
