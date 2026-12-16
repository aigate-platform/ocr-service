"""Ephemeral test credentials. Only the public verification key reaches OCR."""
from datetime import datetime, timedelta, timezone

import jwt
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

from ocr.contract import Access

SIGNER = rsa.generate_private_key(public_exponent=65537, key_size=2048)
PUBLIC = SIGNER.public_key().public_bytes(
    serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
)
ACCESS = Access(PUBLIC, "test", "ocr-service", "file-service", "ocr:recognize")


def token(**overrides):
    claims = dict(
        iss=ACCESS.issuer, aud=ACCESS.audience, sub=ACCESS.subject, scope=ACCESS.scope,
        exp=datetime.now(timezone.utc) + timedelta(hours=1),
    )
    return jwt.encode(claims | overrides, SIGNER, algorithm="RS256")


def server_env(folder):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    now = datetime.now(timezone.utc)
    cert = (
        x509.CertificateBuilder().subject_name(name).issuer_name(name)
        .public_key(key.public_key()).serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1)).not_valid_after(now + timedelta(hours=1))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName("localhost")]), critical=False)
        .sign(key, hashes.SHA256())
    )
    (folder / "tls.pem").write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    (folder / "tls.key").write_bytes(key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    ))
    (folder / "public.pem").write_bytes(PUBLIC)
    return {
        "OCR_TLS_CERT": str(folder / "tls.pem"), "OCR_TLS_KEY": str(folder / "tls.key"),
        "OCR_PUBLIC_KEY": str(folder / "public.pem"), "OCR_ISSUER": ACCESS.issuer,
        "OCR_AUDIENCE": ACCESS.audience, "OCR_SUBJECT": ACCESS.subject, "OCR_SCOPE": ACCESS.scope,
    }
