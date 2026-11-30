# Changelog

All notable changes to **FaceTrust** are documented in this file.

## [0.1.0] - 2026-11-30

### Added
- **5-Stage Biometric Pipeline**: BlazeFace detection, MiniFASNetV2 ($2.7\times$ context crop) anti-spoofing, canonical 4-point partial affine $112 \times 112$ alignment, ArcFace MobileFaceNet 512-D embeddings, and cosine similarity matching.
- **Persistent SQLite & Snapshots**: Zero-dependency `SQLiteStorage` (`storage="sqlite:///faces.db"`) and compressed `.npz` `MemoryStorage.save()` / `load()`.
- **Multi-Face Group Identification**: `identify_all()`, `a_identify_all()`, and `get_all_embeddings()` using single batched ONNX inference across all detected faces.
- **Multi-Frame Video Liveness**: `check_video_liveness()` and `a_check_video_liveness()` combining passive anti-spoofing scores with normalized inter-frame landmark motion.
- **Pose, Lighting & Presets**: Landmark yaw asymmetry ratio (`compute_yaw_ratio`), face brightness checks (`compute_brightness`), `assess_face_quality()`, and named configuration presets (`fast`, `balanced`, `strict`, `ekyc`, `kiosk`).
- **Turnkey FastAPI Microservice**: `facetrust.server.create_app()` with `/health`, `/verify`, `/liveness`, `/enroll`, `/identify`, `/identify-all`, `DELETE /identities/{id}`, plus `facetrust serve`.
- **Benchmarks & CLI**: Latency and accuracy evaluation (`benchmark_latency`, `evaluate_pairs` FAR/FRR, `evaluate_liveness` APCER/BPCER) and `facetrust` CLI (`info`, `prefetch`, `verify`, `liveness`, `benchmark`, `serve`).
- **Dynamic Plugin System**: `ModelRegistry` supporting runtime registration via decorators and Dependency Injection.
- **Domain Exception Hierarchy**: `FaceTrustError`, `NoFaceDetectedError`, `SpoofAttackError`, `QualityCheckError`, `ImageDecodeError`, and `ModelDownloadError`.
- **LangChain Native Integration**: `FaceTrustEmbeddings` (direct LangChain `Embeddings` override) and `LangChainVectorStoreAdapter`.
- **CI/CD**: GitHub Actions matrix testing across Python 3.9–3.12 with Ruff lint checks.

### Fixed
- Forwarded `cache_dir` properly across BlazeFace, MiniFASNet, and ArcFace backends.
- Removed hardcoded machine paths in `blazeface.py` and added thread-safety locking around MediaPipe inference.
- Hardened `ModelManager` with atomic `.tmp` downloads, `./models` fallback isolation, and SHA-256 checksum verification.
