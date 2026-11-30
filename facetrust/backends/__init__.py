"""
Built-in backend plugins namespace with lazy registration.
"""

from importlib import import_module
from typing import Any

_BUILTIN_MODULES = (
    "facetrust.backends.detection.blazeface",
    "facetrust.backends.antispoof.minifasnet",
    "facetrust.backends.alignment.affine_112",
    "facetrust.backends.embedding.arcface",
    "facetrust.backends.storage.memory",
    "facetrust.backends.storage.sqlite",
    "facetrust.backends.storage.langchain",
)

_EXPORT_MAP = {
    "BlazeFaceDetector": ("facetrust.backends.detection.blazeface", "BlazeFaceDetector"),
    "MiniFASNetAntiSpoofer": ("facetrust.backends.antispoof.minifasnet", "MiniFASNetAntiSpoofer"),
    "Affine112Aligner": ("facetrust.backends.alignment.affine_112", "Affine112Aligner"),
    "ArcFaceMobileEmbedder": ("facetrust.backends.embedding.arcface", "ArcFaceMobileEmbedder"),
    "MemoryStorage": ("facetrust.backends.storage.memory", "MemoryStorage"),
    "SQLiteStorage": ("facetrust.backends.storage.sqlite", "SQLiteStorage"),
    "LangChainVectorStoreAdapter": (
        "facetrust.backends.storage.langchain",
        "LangChainVectorStoreAdapter",
    ),
}


def register_builtins() -> None:
    """Imports all built-in backend modules so their ModelRegistry decorators run."""
    for mod_path in _BUILTIN_MODULES:
        import_module(mod_path)


def __getattr__(name: str) -> Any:
    if name in _EXPORT_MAP:
        mod_path, attr = _EXPORT_MAP[name]
        val = getattr(import_module(mod_path), attr)
        globals()[name] = val
        return val
    raise AttributeError(f"module 'facetrust.backends' has no attribute '{name}'")


__all__ = [
    "register_builtins",
    "BlazeFaceDetector",
    "MiniFASNetAntiSpoofer",
    "Affine112Aligner",
    "ArcFaceMobileEmbedder",
    "MemoryStorage",
    "SQLiteStorage",
    "LangChainVectorStoreAdapter",
]
