"""Synthetic fixtures and a minimal stand-in for C-04. Never imported by OCR."""
import os
from io import BytesIO
from time import perf_counter
from uuid import uuid4

import httpx
import pymupdf
from PIL import Image, ImageDraw, ImageFont

SAMPLES = {
    "ru": "Отчёт за апрель\nОплата получена 12 апреля.\nСумма заказа 1250 рублей.",
    "en": "Monthly report\nPayment received on April 12.\nOrder total 1250 dollars.",
    "ru_small": "Счёт № 381-Б\nПодъезд 6, этаж 3.\nТелефон +7 (000) 555-01-02",
    "en_small": "Invoice #381-B\nUnit 6, floor 3.\nReference I1l0O-555-01-02",
}
Q2_TIMEOUT = 900
OCR_TIMEOUT = 60
OCR_URL = "/internal/v1/ocr/recognize"


def scan(text, small=False, jpeg=False):
    image = Image.new("RGB", (1100, 500), "white")
    font = ImageFont.truetype("arial.ttf" if os.name == "nt" else "DejaVuSans.ttf", 46)
    ImageDraw.Draw(image).multiline_text((60, 90), text, "black", font, spacing=42)
    if small:
        image = image.resize((190, 86))
    with BytesIO() as data:
        image.save(data, format="JPEG" if jpeg else "PNG", quality=45 if small else 95)
        return data.getvalue()


def pdf(images, mixed=False):
    with pymupdf.open() as doc:
        if mixed:
            doc.new_page().insert_text((50, 80), "Cover page")
        for image in images:
            page = doc.new_page(width=550, height=250)
            page.insert_image(page.rect, stream=image)
        return doc.tobytes()


def pages(data):
    if not data.startswith(b"%PDF"):
        yield None, "", data
        return
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        for page in doc:
            text = page.get_text().strip()
            image = None if text else page.get_pixmap(dpi=144).tobytes("png")
            yield page.number + 1, text, image


def request(client, image, page=None, file_id="sample", job_id="sample", timeout=OCR_TIMEOUT):
    fields = {"file_id": file_id, "job_id": job_id}
    if page is not None:
        fields["page"] = str(page)
    return client.post(
        OCR_URL, data=fields, files={"image": ("scan", image)},
        headers={"X-Trace-Id": uuid4().hex}, timeout=httpx.Timeout(timeout, connect=min(3, timeout)),
    )


def inference_ms(response):
    return float(response.headers["Server-Timing"].split("dur=")[1])


class FileWorker:
    def __init__(self, client):
        self.client = client
        self.meta = {}

    def extract(self, name, data, queued_at):
        if name in self.meta:
            return self.meta[name]
        start = perf_counter()
        job_id = uuid4().hex
        texts, timings = [], []
        for number, text, image in pages(data):
            if image is not None:
                remaining = queued_at + Q2_TIMEOUT - perf_counter()
                if remaining <= 0:
                    raise TimeoutError("Q2 deadline exceeded")
                before = perf_counter()
                response = request(self.client, image, number, name, job_id, min(remaining, OCR_TIMEOUT))
                response.raise_for_status()
                timings.append({
                    "page": number,
                    "call_ms": round((perf_counter() - before) * 1000, 2),
                    "ocr_ms": inference_ms(response),
                })
                result = response.json()
                for segment in result.get("segments", []):
                    assert segment["locator"].get("page") == number
                text = result["text"]
            texts.append(text)
        if not any(t.strip() for t in texts):
            raise ValueError("No readable text")
        end = perf_counter()
        if end - queued_at > Q2_TIMEOUT:
            raise TimeoutError("Q2 deadline exceeded")
        self.meta[name] = {
            "text": "\n".join(texts), "calls": timings,
            "wait_s": round(start - queued_at, 4), "work_s": round(end - start, 4),
            "total_s": round(end - queued_at, 4),
        }
        return self.meta[name]
