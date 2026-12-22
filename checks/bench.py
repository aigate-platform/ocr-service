"""Exercise the local HTTPS service with synthetic samples."""
import json
import os
import platform
import ssl
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

import httpx
import psutil
from rapidfuzz.distance import Levenshtein

from checks.documents import SAMPLES, FileWorker, inference_ms, pdf, request, scan
from checks.identity import server_env, token

OUTPUT = Path(os.getenv("OCR_RESULTS", "results"))


@contextmanager
def server(timeout=60):
    with TemporaryDirectory() as folder:
        env = os.environ | server_env(Path(folder)) | {
            "OCR_TIMEOUT": str(timeout), "OCR_HOST": "127.0.0.1",
            "OCR_MODEL_DIR": os.getenv("OCR_MODEL_DIR", "models"),
        }
        context = ssl.create_default_context(cafile=env["OCR_TLS_CERT"])
        with httpx.Client(
            base_url="https://localhost:8443", verify=context, trust_env=False,
            headers={"Authorization": "Bearer " + token()},
        ) as client:
            start = perf_counter()
            process = subprocess.Popen([sys.executable, "-m", "ocr"], env=env)
            try:
                while process.poll() is None and perf_counter() - start < 120:
                    try:
                        ready = client.get("/ready", timeout=3).status_code == 200
                    except httpx.ConnectError:
                        ready = False
                    if ready:
                        child = psutil.Process(process.pid)
                        if os.name == "nt":
                            # The Windows venv launcher runs Python as a child process.
                            child = next(iter(child.children()), child)
                            child.cpu_affinity(child.cpu_affinity()[:2])
                        yield client, child.pid, round(perf_counter() - start, 3)
                        return
                    sleep(0.2)
                raise RuntimeError("OCR did not start")
            finally:
                client.close()
                process.terminate()
                process.wait(timeout=65)


def peak_mb(pid):
    if os.name == "nt":
        return round(psutil.Process(pid).memory_info().peak_wset / 1024**2, 1)
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return round(int(line.split()[1]) / 1024, 1)
    raise RuntimeError("Cannot measure peak RSS")


def quality(client, pid):
    rows = {}
    for name, reference in SAMPLES.items():
        jpeg = name.startswith("en")
        image = scan(reference, small=name.endswith("small"), jpeg=jpeg)
        response = request(client, image)
        response.raise_for_status()
        result = response.json()
        actual = result["text"]
        distance = Levenshtein.distance(reference, actual)
        rows[name] = {
            "reference": reference, **result, "errors": distance, "chars": len(reference),
            "cer": round(distance / len(reference), 5),
            "ocr_ms": inference_ms(response),
            "peak_rss_mib": peak_mb(pid),
        }
        extension = "jpg" if jpeg else "png"
        (OUTPUT / f"{name}.{extension}").write_bytes(image)
        print(name, actual, rows[name]["cer"])
    return rows


def check_documents(worker, images, samples):
    mixed = pdf(images, mixed=True)
    metadata = worker.extract("mixed", mixed, perf_counter())
    assert metadata["text"] == "Cover page\n" + "\n".join(samples[k]["text"] for k in ("ru", "en"))
    assert [row["page"] for row in metadata["calls"]] == [2, 3]
    assert worker.extract("mixed", mixed, perf_counter()) is metadata
    assert request(worker.client, scan("")).json() == {"text": "", "segments": []}
    try:
        worker.extract("damaged", b"broken", perf_counter())
    except httpx.HTTPStatusError as exc:
        assert exc.response.status_code == 422 and "damaged" not in worker.meta
    else:
        raise AssertionError("Corrupt image accepted")
    return metadata


def load(worker, images, pid):
    docs = {n: pdf([images[i % 2] for i in range(n)]) for n in (1, 10, 100)}
    results = {}
    # Submit all three documents together to a single simulated Q2 consumer.
    with ThreadPoolExecutor(max_workers=1) as queue:
        jobs = {n: queue.submit(worker.extract, str(n), doc, perf_counter()) for n, doc in docs.items()}
        for n, job in jobs.items():
            result = job.result().copy()
            expected = "\n".join(SAMPLES["en" if i % 2 else "ru"] for i in range(n))
            result["matches_reference"] = result.pop("text") == expected
            calls = result["calls"]
            assert len(calls) == n
            result["peak_rss_mib"] = peak_mb(pid)
            result["avg_ocr_ms"] = round(mean(row["ocr_ms"] for row in calls), 2)
            result["avg_call_ms"] = round(mean(row["call_ms"] for row in calls), 2)
            results[n] = result
            print(n, {k: v for k, v in result.items() if k != "calls"})
    return results


def main():
    from numpy.core._multiarray_umath import __cpu_features__

    OUTPUT.mkdir(exist_ok=True)
    report = {
        "platform": platform.platform(),
        "avx": [k for k, v in __cpu_features__.items() if v and k.startswith("AVX")],
    }
    images = [scan(SAMPLES["ru"]), scan(SAMPLES["en"], jpeg=True)]
    with server() as (client, pid, startup):
        report["startup_s"] = startup
        report["quality"] = quality(client, pid)
        worker = FileWorker(client)
        report["mixed"] = check_documents(worker, images, report["quality"])
        client.headers["Authorization"] = "Bearer " + token(sub="other")
        report["forbidden"] = request(client, images[0]).status_code
        assert report["forbidden"] == 403
        client.headers["Authorization"] = "Bearer " + token()
        report["load"] = load(worker, images, pid)
        metrics = httpx.get("http://127.0.0.1:9101/metrics").text
        assert 'ocr_ready 1.0' in metrics and 'ocr_calls_total{status="200"}' in metrics
    with server(timeout=0.05) as (client, _, _):
        report["timeout"] = request(client, images[0]).status_code
        report["overload"] = request(client, images[1]).status_code
        assert (report["timeout"], report["overload"]) == (504, 429)
    (OUTPUT / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
