import logging
import os
from pathlib import Path

import uvicorn
from cryptography.hazmat.primitives.asymmetric.rsa import RSAPublicKey
from cryptography.hazmat.primitives.serialization import load_pem_public_key
from prometheus_client import start_http_server

from .api import create_app
from .contract import Access
from .engine import configure_cpu


def main():
    access = Access(
        public_key=Path(os.environ["OCR_PUBLIC_KEY"]).read_bytes(),
        issuer=os.environ["OCR_ISSUER"],
        audience=os.environ["OCR_AUDIENCE"],
        subject=os.environ["OCR_SUBJECT"],
        scope=os.environ["OCR_SCOPE"],
    )
    if not isinstance(load_pem_public_key(access.public_key), RSAPublicKey):
        raise ValueError("Expected RSA verification key")
    configure_cpu()
    import paddle

    # Uvicorn must own SIGTERM to finish in-flight requests during shutdown.
    paddle.disable_signal_handler()
    logging.getLogger("python_multipart").setLevel(logging.ERROR)
    app = create_app(access, float(os.getenv("OCR_TIMEOUT", "60")))
    host = os.getenv("OCR_HOST", "0.0.0.0")
    start_http_server(9101, addr=host)
    uvicorn.run(
        app, host=host, port=8443, workers=1, access_log=False,
        ssl_certfile=os.environ["OCR_TLS_CERT"], ssl_keyfile=os.environ["OCR_TLS_KEY"],
    )


if __name__ == "__main__":
    main()
