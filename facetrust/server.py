"""
Turnkey FastAPI Microservice Factory for FaceTrust.
Requires `pip install facetrust[server]`.
"""

from contextlib import asynccontextmanager
import os
import secrets
from typing import Any, Dict, List, Optional

from facetrust import __version__
from facetrust.core.client import FaceTrust
from facetrust.core.exceptions import (
    FaceTrustError,
    ImageDecodeError,
    NoFaceDetectedError,
    QualityCheckError,
    SpoofAttackError,
)
from facetrust.utils.image import DEFAULT_MAX_IMAGE_BYTES

_EXCEPTION_STATUS: Dict[type, int] = {
    ImageDecodeError: 400,
    NoFaceDetectedError: 422,
    QualityCheckError: 422,
    SpoofAttackError: 403,
}


def create_app(
    auth: Optional[FaceTrust] = None,
    api_key: Optional[str] = None,
    max_upload_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
    cors_origins: Optional[List[str]] = None,
    **facetrust_kwargs: Any,
):
    """Creates a configured FastAPI application wrapping a FaceTrust instance."""
    try:
        from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
        from fastapi.middleware.cors import CORSMiddleware
        from fastapi.responses import JSONResponse
    except ImportError as exc:
        raise ImportError(
            "FastAPI server extras are not installed. Run: pip install 'facetrust[server]'"
        ) from exc

    resolved_key = api_key if api_key is not None else os.getenv("FACETRUST_API_KEY")
    owns_client = auth is None
    client_holder: Dict[str, Optional[FaceTrust]] = {"client": auth}

    def _get_client() -> FaceTrust:
        if client_holder["client"] is None:
            client_holder["client"] = FaceTrust(**facetrust_kwargs)
        return client_holder["client"]

    async def _require_api_key(request: Request) -> None:
        if not resolved_key:
            return
        header_key = request.headers.get("x-api-key")
        auth_header = request.headers.get("authorization", "")
        bearer = auth_header[7:].strip() if auth_header.lower().startswith("bearer ") else None
        candidate = header_key or bearer or ""
        if not secrets.compare_digest(candidate, resolved_key):
            raise HTTPException(status_code=401, detail="Invalid or missing API key.")

    async def _read_upload(upload: UploadFile) -> bytes:
        chunks: List[bytes] = []
        total = 0
        while True:
            chunk = await upload.read(65536)
            if not chunk:
                break
            total += len(chunk)
            if max_upload_bytes > 0 and total > max_upload_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"Uploaded image exceeds max limit ({max_upload_bytes} bytes).",
                )
            chunks.append(chunk)
        return b"".join(chunks)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        _get_client()
        yield
        if owns_client and client_holder["client"] is not None:
            client_holder["client"].close()

    app = FastAPI(
        title="FaceTrust Biometric API",
        version=__version__,
        description="Modular Face Authentication, Anti-Spoofing & 1:N Gallery Microservice",
        lifespan=lifespan,
    )

    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cors_origins,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    @app.exception_handler(FaceTrustError)
    async def _handle_facetrust_error(_req: Request, exc: FaceTrustError):
        status = _EXCEPTION_STATUS.get(type(exc), 500)
        body: Dict[str, Any] = {"detail": str(exc)}
        if isinstance(exc, SpoofAttackError):
            body["attack_type"] = exc.attack_type
            body["confidence"] = exc.confidence
        return JSONResponse(status_code=status, content=body)

    auth_dep = [Depends(_require_api_key)]

    @app.get("/health")
    async def health():
        client = _get_client()
        return {
            "status": "ok",
            "version": __version__,
            "identities_count": client.storage.count(),
        }

    @app.post("/verify", dependencies=auth_dep)
    async def verify(
        image1: UploadFile = File(...),
        image2: UploadFile = File(...),
        threshold: Optional[float] = Query(default=None),
        liveness_mode: Optional[str] = Query(default=None),
    ):
        client = _get_client()
        b1 = await _read_upload(image1)
        b2 = await _read_upload(image2)
        res = await client.a_verify(
            b1, b2, threshold=threshold, liveness_mode=liveness_mode
        )
        payload = res.model_dump()
        payload["is_trusted"] = res.is_trusted
        return payload

    @app.post("/liveness", dependencies=auth_dep)
    async def liveness(image: UploadFile = File(...)):
        client = _get_client()
        raw = await _read_upload(image)
        res = await client.a_check_liveness(raw)
        return res.model_dump()

    @app.post("/enroll", dependencies=auth_dep)
    async def enroll(
        identity_id: str = Form(...),
        image: UploadFile = File(...),
        require_liveness: bool = Form(default=True),
    ):
        client = _get_client()
        raw = await _read_upload(image)
        emb = await client.a_enroll(
            identity_id, raw, require_liveness=require_liveness
        )
        return {
            "enrolled": True,
            "identity_id": identity_id,
            "embedding_dim": int(emb.shape[0]),
        }

    @app.post("/identify", dependencies=auth_dep)
    async def identify(
        image: UploadFile = File(...),
        top_k: int = Query(default=1, ge=1),
        threshold: Optional[float] = Query(default=None),
        check_liveness: bool = Query(default=True),
    ):
        client = _get_client()
        raw = await _read_upload(image)
        matches = await client.a_identify(
            raw, top_k=top_k, threshold=threshold, check_liveness=check_liveness
        )
        return {"matches": [m.model_dump() for m in matches]}

    @app.post("/identify-all", dependencies=auth_dep)
    async def identify_all(
        image: UploadFile = File(...),
        top_k: int = Query(default=1, ge=1),
        threshold: Optional[float] = Query(default=None),
        check_liveness: bool = Query(default=True),
    ):
        client = _get_client()
        raw = await _read_upload(image)
        results = await client.a_identify_all(
            raw, top_k=top_k, threshold=threshold, check_liveness=check_liveness
        )
        return {"faces": [f.model_dump() for f in results]}

    @app.delete("/identities/{identity_id}", dependencies=auth_dep)
    async def delete_identity(identity_id: str):
        client = _get_client()
        deleted = client.storage.delete(identity_id)
        return {"deleted": deleted, "identity_id": identity_id}

    return app
