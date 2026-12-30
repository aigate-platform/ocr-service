import os
from pathlib import Path

DETECTOR = "PP-OCRv5_mobile_det"
RECOGNIZER = "eslav_PP-OCRv5_mobile_rec"
CPU_THREADS = 2


def configure_cpu():
    os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
    if int(os.getenv("OCR_THREADS", CPU_THREADS)) != CPU_THREADS or int(os.getenv("OCR_WORKERS", "1")) != 1:
        raise ValueError("This profile requires OCR_THREADS=2 and OCR_WORKERS=1")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = str(CPU_THREADS)


def load_model():
    root = Path(os.environ["OCR_MODEL_DIR"])
    for model in (DETECTOR, RECOGNIZER):
        for suffix in ("json", "pdiparams", "yml"):
            if not (root / model / f"inference.{suffix}").is_file():
                raise FileNotFoundError(f"Incomplete local model {model}")

    import cv2
    import numpy as np
    from paddleocr import PaddleOCR

    cv2.setNumThreads(CPU_THREADS)
    engine = PaddleOCR(
        device="cpu", cpu_threads=CPU_THREADS, enable_mkldnn=True,
        text_detection_model_name=DETECTOR,
        text_detection_model_dir=str(root / DETECTOR),
        text_recognition_model_name=RECOGNIZER,
        text_recognition_model_dir=str(root / RECOGNIZER),
        use_doc_orientation_classify=False, use_doc_unwarping=False,
        use_textline_orientation=False,
        text_det_limit_type="max", text_det_limit_side_len=1280,
    )

    def recognize(image, page):
        bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        result, = engine.predict(bgr)
        return format_result(result, page)

    return recognize


def format_result(result, page):
    segments = []
    separator = "\n"
    start = 0
    for line in result["rec_texts"]:
        if not line.strip():
            continue
        end = start + len(line)
        locator = {"start_char": start, "end_char": end}
        if page is not None:
            locator["page"] = page
        segments.append({"text": line, "locator": locator})
        start = end + len(separator)
    return {"text": separator.join(s["text"] for s in segments), "segments": segments}
