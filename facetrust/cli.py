"""
Command-Line Interface for FaceTrust.
Provides diagnostics, model prefetching, verification, benchmarking, and API serving.
"""

import argparse
import json
from pathlib import Path
from typing import List, Optional

import facetrust.backends  # noqa: F401
from facetrust import __version__
from facetrust.core.client import FaceTrust
from facetrust.core.config import PRESETS
from facetrust.core.registry import ModelRegistry
from facetrust.utils.benchmark import benchmark_latency
from facetrust.utils.downloader import ModelManager


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="facetrust",
        description="FaceTrust Biometric Face Authentication & Anti-Spoofing CLI",
    )
    parser.add_argument("--version", action="version", version=f"facetrust {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. info
    sub.add_parser("info", help="Display available registered backends and package metadata")

    # 2. prefetch
    prefetch_p = sub.add_parser("prefetch", help="Pre-download and cache default model weights")
    prefetch_p.add_argument("--cache-dir", type=Path, default=None, help="Custom model cache dir")

    # 3. verify
    verify_p = sub.add_parser("verify", help="Verify two face images (1:1)")
    verify_p.add_argument("image1", help="Path or URL to first/probe face image")
    verify_p.add_argument("image2", help="Path or URL to second/reference face image")
    verify_p.add_argument("--threshold", type=float, default=None, help="Match threshold")
    verify_p.add_argument(
        "--preset", choices=list(PRESETS.keys()), default="balanced", help="Config preset"
    )
    verify_p.add_argument(
        "--liveness-mode",
        choices=["both", "probe_only", "reference_only", "none"],
        default=None,
        help="Anti-spoofing mode for 1:1 verification",
    )
    verify_p.add_argument("--device", default="cpu", choices=["cpu", "cuda", "tensorrt"])
    verify_p.add_argument("--json", action="store_true", help="Print structured JSON output")

    # 4. liveness
    live_p = sub.add_parser("liveness", help="Evaluate anti-spoofing liveness on an image")
    live_p.add_argument("image", help="Path or URL to face image")
    live_p.add_argument("--threshold", type=float, default=0.60, help="Liveness threshold")
    live_p.add_argument("--device", default="cpu", choices=["cpu", "cuda", "tensorrt"])
    live_p.add_argument("--json", action="store_true", help="Print structured JSON output")

    # 5. benchmark
    bench_p = sub.add_parser("benchmark", help="Profile per-stage inference latency and FPS")
    bench_p.add_argument("image", help="Path or URL to a sample face image")
    bench_p.add_argument("--iterations", type=int, default=10, help="Number of timed runs")
    bench_p.add_argument("--device", default="cpu", choices=["cpu", "cuda", "tensorrt"])
    bench_p.add_argument("--no-liveness", action="store_true", help="Skip Stage 2 liveness")
    bench_p.add_argument("--json", action="store_true", help="Print structured JSON output")

    # 6. serve
    serve_p = sub.add_parser("serve", help="Start FastAPI REST microservice (requires [server])")
    serve_p.add_argument("--host", default="127.0.0.1", help="Bind host address")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port")
    serve_p.add_argument(
        "--storage",
        default="memory",
        help="Storage backend (e.g., 'memory' or 'sqlite:///faces.db')",
    )
    serve_p.add_argument(
        "--preset", choices=list(PRESETS.keys()), default="balanced", help="Config preset"
    )
    serve_p.add_argument("--device", default="cpu", choices=["cpu", "cuda", "tensorrt"])
    serve_p.add_argument("--api-key", default=None, help="Optional API key for protected routes")
    serve_p.add_argument(
        "--max-upload-mb", type=int, default=15, help="Max upload size in megabytes"
    )

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "info":
        payload = {
            "version": __version__,
            "presets": list(PRESETS.keys()),
            "registered_backends": ModelRegistry.list_available(),
        }
        print(json.dumps(payload, indent=2))
        return 0

    if args.command == "prefetch":
        paths = ModelManager.prefetch_all(cache_dir=args.cache_dir)
        for p in paths:
            print(f"Cached: {p}")
        return 0

    if args.command == "verify":
        with FaceTrust(device=args.device, preset=args.preset) as auth:
            res = auth.verify(
                args.image1,
                args.image2,
                threshold=args.threshold,
                liveness_mode=args.liveness_mode,
            )
        if args.json:
            data = res.model_dump()
            data["is_trusted"] = res.is_trusted
            print(json.dumps(data, indent=2))
        else:
            print(
                f"Status: {res.status} | Match: {res.is_match} | Trusted: {res.is_trusted} "
                f"| Similarity: {res.similarity:.4f} (Threshold: {res.threshold:.2f})"
            )
        return 0 if res.is_trusted else 1

    if args.command == "liveness":
        with FaceTrust(device=args.device, liveness_threshold=args.threshold) as auth:
            res = auth.check_liveness(args.image)
        if args.json:
            print(json.dumps(res.model_dump(), indent=2))
        else:
            print(
                f"Label: {res.label} | Is Real: {res.is_real} "
                f"| Confidence: {res.confidence:.4f} | Attack: {res.attack_type}"
            )
        return 0 if res.is_real else 1

    if args.command == "benchmark":
        with FaceTrust(device=args.device) as auth:
            metrics = benchmark_latency(
                auth,
                args.image,
                iterations=args.iterations,
                check_liveness=not args.no_liveness,
            )
        if args.json:
            print(json.dumps(metrics, indent=2))
        else:
            print(
                f"Iterations: {metrics['iterations']} | Mean Total: {metrics['mean_total_ms']} ms "
                f"(P95: {metrics['p95_total_ms']} ms) | Throughput: {metrics['fps']} FPS"
            )
        return 0

    if args.command == "serve":
        try:
            import uvicorn
        except ImportError as exc:
            raise ImportError(
                "Uvicorn is required for `facetrust serve`. Run: pip install 'facetrust[server]'"
            ) from exc
        from facetrust.server import create_app

        app = create_app(
            preset=args.preset,
            storage=args.storage,
            device=args.device,
            api_key=args.api_key,
            max_upload_bytes=max(1, args.max_upload_mb) * 1024 * 1024,
        )
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
