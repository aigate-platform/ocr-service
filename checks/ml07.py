"""Verify the O01 fixtures against ocr.yaml and the local HTTPS service."""
import json
import re
from pathlib import Path

import yaml
from jsonschema import Draft202012Validator
from rapidfuzz.distance import Levenshtein

from checks.documents import OCR_TIMEOUT, OCR_URL, inference_ms, pages, request

ROOT = Path(__file__).resolve().parent
FIXTURES = ROOT / "fixtures" / "o01_ocr"
SPEC = yaml.safe_load((ROOT.parent / "ocr.yaml").read_text(encoding="utf-8"))
OPERATION = SPEC["paths"][OCR_URL]["post"]


def cases(name):
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


def response_schema(response):
    return Draft202012Validator(response["content"]["application/json"]["schema"])


MULTIPART = Draft202012Validator(OPERATION["requestBody"]["content"]["multipart/form-data"]["schema"])
SUCCESS = response_schema(OPERATION["responses"]["200"])
ERROR = response_schema(SPEC["components"]["responses"]["Error"])
ERROR_CODES = {case["http_status"]: case["body"]["code"] for case in cases("error_responses")}


def check_error(response, status):
    assert response.status_code == status
    body = response.json()
    ERROR.validate(body)
    assert body["code"] == ERROR_CODES[status]
    assert body["trace_id"] == response.request.headers["X-Trace-Id"]


def check_text(response, name, reference, page):
    response.raise_for_status()
    body = response.json()
    SUCCESS.validate(body)
    text = body["text"]
    assert text == "\n".join(segment["text"] for segment in body["segments"])
    for segment in body["segments"]:
        loc = segment["locator"]
        assert loc.get("page") == page
        assert text[loc["start_char"]:loc["end_char"]] == segment["text"]
    assert bool(text) == bool(reference)
    distance = Levenshtein.distance(reference, text)
    cer = f"{distance / len(reference):.2%}" if reference else "blank"
    print(f"{name}: {distance}/{len(reference)} {cer}, {inference_ms(response):.1f} ms")


def reference_text(path):
    return path.with_suffix(".expected.txt").read_text(encoding="utf-8").removesuffix("\n")


def check_scans(client):
    for case in cases("valid_requests"):
        path = FIXTURES / case["file_path"]
        response = client.post(
            OCR_URL, data=case["fields"],
            files={"image": (path.name, path.read_bytes(), case["media_type"])},
            headers={"X-Trace-Id": case["headers"]["X-Trace-Id"]}, timeout=OCR_TIMEOUT,
        )
        check_text(response, path.name, reference_text(path), case["fields"].get("page"))

    scans = FIXTURES / "scans"
    for name in ("ru_en_mixed.png", "ru_noisy_skewed.png"):
        path = scans / name
        check_text(request(client, path.read_bytes()), name, reference_text(path), None)
    for name in ("corrupted.png", "unsupported.txt"):
        check_error(request(client, (scans / name).read_bytes()), 422)


def check_pdf(client):
    path = FIXTURES / "scans" / "multipage_scan.pdf"
    data = path.read_bytes()
    check_error(request(client, data), 422)
    references = re.split(r"--- PAGE \d+ ---\n", reference_text(path))[1:]
    for (page, _, image), reference in zip(pages(data), references, strict=True):
        response = request(client, image, page)
        check_text(response, f"{path.name} #{page}", reference.removesuffix("\n\n"), page)


if __name__ == "__main__":
    from checks.bench import server

    with server() as (client, _, _):
        check_scans(client)
        check_pdf(client)
