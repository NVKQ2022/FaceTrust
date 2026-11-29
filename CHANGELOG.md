# Changelog

All notable changes to **FaceTrust** are documented in this file.

## [0.1.0] - 2026-11-30

### Added
- **5-Stage Biometric Pipeline**: BlazeFace detection, MiniFASNetV2 ($2.7\times$ context crop) anti-spoofing, canonical 4-point partial affine $112 \times 112$ alignment, ArcFace MobileFaceNet 512-D embeddings, and cosine similarity matching.
- **Dynamic Plugin System**: `ModelRegistry` supporting runtime registration via decorators and Dependency Injection.
- **Domain Exception Hierarchy**: `FaceTrustError`, `NoFaceDetectedError`, `SpoofAttackError`, `QualityCheckError`, `ImageDecodeError`, and `ModelDownloadError` (backward-compatible with `ValueError` / `RuntimeError`).
- **eKYC & Production Features**: Asymmetric `liveness_mode` (`"both"`, `"probe_only"`, `"reference_only"`, `"none"`), minimum face size & Laplacian blur quality gates, face selection strategies (`"prominent"`, `"largest"`, `"confidence"`), and true batched tensor inference in `get_embeddings_batch`.
- **Full Async API**: Non-blocking `a_verify`, `a_enroll`, `a_identify`, `a_check_liveness`, and `a_get_embedding`.
- **LangChain Native Integration**: `FaceTrustEmbeddings` (direct LangChain `Embeddings` override) and `LangChainVectorStoreAdapter` with optional distance-to-similarity normalization.
- **Multi-Template Gallery**: Thread-safe `MemoryStorage` supporting multiple facial templates per identity.
- **CLI & CI**: `facetrust` CLI (`info`, `prefetch`, `verify`, `liveness`) and GitHub Actions CI matrix across Python 3.9–3.12.

### Fixed
- Forwarded `cache_dir` properly across BlazeFace, MiniFASNet, and ArcFace backends.
- Removed hardcoded machine paths in `blazeface.py` and added thread-safety locking around MediaPipe inference.
- Hardened `ModelManager` with atomic `.tmp` downloads and SHA-256 verification.
