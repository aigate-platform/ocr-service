from dataclasses import dataclass
from io import BytesIO

import jwt
from PIL import Image, ImageOps
from python_multipart.exceptions import MultipartParseError
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.requests import Request

MAX_PIXELS = 25_000_000
MAX_BODY_BYTES = 128 * 1024**2
TEXT_FIELDS = {"file_id", "job_id", "page"}
ERROR_CODES = {
    400: "INVALID_REQUEST",
    401: "UNAUTHORIZED",
    403: "FORBIDDEN",
    413: "PAYLOAD_TOO_LARGE",
    422: "UNSUPPORTED_MEDIA_CONTENT",
    429: "OCR_CAPACITY_EXCEEDED",
    503: "SERVICE_UNAVAILABLE",
    504: "OCR_TIMEOUT",
}


class Failure(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.code = ERROR_CODES[status]


@dataclass(frozen=True)
class Access:
    public_key: bytes
    issuer: str
    audience: str
    subject: str
    scope: str

    def check(self, authorization: str) -> None:
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer" or not token:
            raise Failure(401, "Bearer token required")
        try:
            claims = jwt.decode(
                token, self.public_key, algorithms=["RS256"], issuer=self.issuer,
                audience=self.audience, options={"require": ["exp", "sub"]},
            )
        except jwt.InvalidTokenError:
            raise Failure(401, "Invalid token") from None
        scopes = claims.get("scope")
        if (claims["sub"] != self.subject or not isinstance(scopes, str)
                or self.scope not in scopes.split()):
            raise Failure(403, "OCR permission required")


class BodyTooLarge(MultiPartException):
    pass


async def limited_body(request: Request):
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > MAX_BODY_BYTES:
            raise BodyTooLarge("Request body too large")
        yield chunk


async def read_input(request: Request) -> tuple[bytes, int | None]:
    media_type = request.headers.get("content-type", "").partition(";")[0]
    if media_type.strip().lower() != "multipart/form-data":
        raise Failure(400, "Expected multipart/form-data")
    parser = MultiPartParser(
        request.headers, limited_body(request), max_files=1, max_fields=len(TEXT_FIELDS)
    )
    try:
        form = await parser.parse()
    except BodyTooLarge:
        raise Failure(413, "Request body too large") from None
    except MultiPartException:
        raise Failure(400, "Invalid multipart fields") from None
    except (MultipartParseError, ValueError, KeyError):
        raise Failure(400, "Malformed multipart body") from None
    try:
        if form.keys() - TEXT_FIELDS - {"image"}:
            raise Failure(400, "Unexpected multipart field")
        image = form.get("image")
        if not isinstance(image, UploadFile) or len(form.multi_items()) != len(form):
            raise Failure(400, "Expected one image and unique fields")
        for field in ("file_id", "job_id"):
            value = form.get(field)
            if not isinstance(value, str) or not value.strip():
                raise Failure(400, f"Missing {field}")
        page = form.get("page")
        if page is not None:
            try:
                page = int(page) if page.isascii() and page.isdecimal() else 0
            except ValueError:
                page = 0
            if page < 1:
                raise Failure(400, "Expected positive page number")
        return await image.read(), page
    finally:
        await form.close()


def decode(data: bytes) -> Image.Image:
    try:
        with Image.open(BytesIO(data), formats=["PNG", "JPEG"]) as image:
            if image.width * image.height > MAX_PIXELS:
                raise Failure(413, "Image exceeds 25 million pixels")
            if getattr(image, "is_animated", False):
                raise Failure(422, "Expected one frame")
            ImageOps.exif_transpose(image, in_place=True)
            if image.has_transparency_data:
                rgba = image.convert("RGBA")
                background = Image.new("RGB", image.size, "white")
                background.paste(rgba, mask=rgba.getchannel("A"))
                return background
            return image.convert("RGB")
    except Image.DecompressionBombError:
        raise Failure(413, "Image exceeds 25 million pixels") from None
    except (OSError, ValueError, SyntaxError):
        raise Failure(422, "Expected decodable PNG or JPEG") from None
