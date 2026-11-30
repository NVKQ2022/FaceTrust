"""
Turnkey FastAPI Microservice Factory for FaceTrust.
Requires `pip install facetrust[server]`.
"""

from contextlib import asynccontextmanager
from typing import Any, Optional

from facetrust import __version__
from facetrust.core.client import FaceTrust
from facetrust.core.exceptions import (
    ImageDecodeError,
    NoFaceDetectedError,
    QualityCheckError,
    SpoofAttackError,
)


def create_app(auth: Optional[FaceTrust] = None, **facetrust_kwargs: Any):
    """Creates a configured FastAPI application wrapping a FaceTrust instance."""
    try:
        from fastapi import FastAPI, File, Form, Query, Request, UploadFile
        from fastapi.responses import JSONResponse
    except ImportError as exc:
        raise ImportError(
            "FastAPI server extras are not installed. Run: pip install 'facetrust[server]'"
        ) from exc

    owns_client = auth is None
    client_holder: dict = {"client": auth}

    def _get_client() -> FaceTrust:
        if client_holder["client"] is None:
            client_holder["client"] = FaceTrust(**facetrust_kwargs)
        return client_holder["client"]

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

    @app.exception_handler(ImageDecodeError)
    async def _decode_err(_req: Request, exc: ImageDecodeError):
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(NoFaceDetectedError)
    async def _no_face_err(_req: Request, exc: NoFaceDetectedError):
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(QualityCheckError)
    async def _quality_err(_req: Request, exc: QualityCheckError):
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(SpoofAttackError)
    async def _spoof_err(_req: Request, exc: SpoofAttackError):
        return JSONResponse(
            status_code=403,
            content={
                "detail": str(exc),
                "attack_type": exc.attack_type,
                "confidence": exc.confidence,
            },
        )

    @app.get("/health")
    async def health():
        client = _get_client()
        return {
            "status": "ok",
            "version": __version__,
            "identities_count": client.storage.count(),
        }

    @app.post("/verify")
    async def verify(
        image1: UploadFile = File(...),
        image2: UploadFile = File(...),
        threshold: Optional[float] = Query(default=None),
        liveness_mode: Optional[str] = Query(default=None),
    ):
        client = _get_client()
        b1, b2 = await image1.read(), await image2.read()
        res = await client.a_verify(
            b1, b2, threshold=threshold, liveness_mode=liveness_mode
        )
        payload = res.model_dump()
        payload["is_trusted"] = res.is_trusted
        return payload

    @app.post("/liveness")
    async def liveness(image: UploadFile = File(...)):
        client = _get_client()
        raw = await image.read()
        res = await client.a_check_liveness(raw)
        return res.model_dump()

    @app.post("/enroll")
    async def enroll(
        identity_id: str = Form(...),
        image: UploadFile = File(...),
        require_liveness: bool = Form(default=True),
    ):
        client = _get_client()
        raw = await image.read()
        emb = await client.a_enroll(
            identity_id, raw, require_liveness=require_liveness
        )
        return {
            "enrolled": True,
            "identity_id": identity_id,
            "embedding_dim": int(emb.shape[0]),
        }

    @app.post("/identify")
    async def identify(
        image: UploadFile = File(...),
        top_k: int = Query(default=1, ge=1),
        threshold: Optional[float] = Query(default=None),
        check_liveness: bool = Query(default=True),
    ):
        client = _get_client()
        raw = await image.read()
        matches = await client.a_identify(
            raw, top_k=top_k, threshold=threshold, check_liveness=check_liveness
        )
        return {"matches": [m.model_dump() for m in matches]}

    @app.post("/identify-all")
    async def identify_all(
        image: UploadFile = File(...),
        top_k: int = Query(default=1, ge=1),
        threshold: Optional[float] = Query(default=None),
        check_liveness: bool = Query(default=True),
    ):
        client = _get_client()
        raw = await image.read()
        results = await client.a_identify_all(
            raw, top_k=top_k, threshold=threshold, check_liveness=check_liveness
        )
        return {"faces": [f.model_dump() for f in results]}

    @app.delete("/identities/{identity_id}")
    async def delete_identity(identity_id: str):
        client = _get_client()
        deleted = client.storage.delete(identity_id)
        return {"deleted": deleted, "identity_id": identity_id}

    return app
