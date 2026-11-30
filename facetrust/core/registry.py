"""
Dynamic Plugin & Model Registry supporting runtime discovery, custom registration,
and Dependency Injection for all FaceTrust sub-backends.
"""

import inspect
from typing import Any, Callable, Dict, Optional, Type, TypeVar, Union
from facetrust.backends.base import (
    BaseAligner,
    BaseAntiSpoofer,
    BaseDetector,
    BaseEmbedder,
    BaseStorage,
)

T = TypeVar("T")


class ModelRegistry:
    """Central registry for dynamically swappable algorithms and backends."""

    _detectors: Dict[str, Type[BaseDetector]] = {}
    _antispoofers: Dict[str, Type[BaseAntiSpoofer]] = {}
    _aligners: Dict[str, Type[BaseAligner]] = {}
    _embedders: Dict[str, Type[BaseEmbedder]] = {}
    _storages: Dict[str, Type[BaseStorage]] = {}
    _builtins_loaded: bool = False

    # --- Internal Helpers ---

    @classmethod
    def _ensure_builtins_loaded(cls) -> None:
        if cls._builtins_loaded:
            return
        cls._builtins_loaded = True
        try:
            from facetrust.backends import register_builtins

            register_builtins()
        except Exception:
            cls._builtins_loaded = False
            raise

    @classmethod
    def _register(
        cls, store: Dict[str, Type[T]], name: str
    ) -> Callable[[Type[T]], Type[T]]:
        cls._ensure_builtins_loaded()

        def decorator(subclass: Type[T]) -> Type[T]:
            store[name.lower()] = subclass
            return subclass

        return decorator

    @classmethod
    def _instantiate(cls, target_cls: Type[Any], **kwargs: Any) -> Any:
        try:
            return target_cls(**kwargs)
        except TypeError:
            sig = inspect.signature(target_cls.__init__)
            valid = set(sig.parameters.keys())
            filtered = {k: v for k, v in kwargs.items() if k in valid}
            return target_cls(**filtered)

    @classmethod
    def _create(
        cls,
        store: Dict[str, Type[T]],
        target: Union[str, T],
        base_cls: Type[T],
        label: str,
        **kwargs: Any,
    ) -> T:
        if isinstance(target, base_cls):
            return target
        cls._ensure_builtins_loaded()
        name = target.lower()
        if name not in store:
            raise KeyError(
                f"{label} '{name}' not found. Available: {list(store.keys())}"
            )
        return cls._instantiate(store[name], **kwargs)

    # --- Decorator Registrars ---

    @classmethod
    def register_detector(
        cls, name: str
    ) -> Callable[[Type[BaseDetector]], Type[BaseDetector]]:
        return cls._register(cls._detectors, name)

    @classmethod
    def register_antispoof(
        cls, name: str
    ) -> Callable[[Type[BaseAntiSpoofer]], Type[BaseAntiSpoofer]]:
        return cls._register(cls._antispoofers, name)

    @classmethod
    def register_aligner(
        cls, name: str
    ) -> Callable[[Type[BaseAligner]], Type[BaseAligner]]:
        return cls._register(cls._aligners, name)

    @classmethod
    def register_embedder(
        cls, name: str
    ) -> Callable[[Type[BaseEmbedder]], Type[BaseEmbedder]]:
        return cls._register(cls._embedders, name)

    @classmethod
    def register_storage(
        cls, name: str
    ) -> Callable[[Type[BaseStorage]], Type[BaseStorage]]:
        return cls._register(cls._storages, name)

    # --- Factory Creators (Support both Name Strings & Custom Instance DI) ---

    @classmethod
    def create_detector(
        cls, target: Union[str, BaseDetector], **kwargs: Any
    ) -> BaseDetector:
        return cls._create(cls._detectors, target, BaseDetector, "Detector", **kwargs)

    @classmethod
    def create_antispoof(
        cls,
        target: Optional[Union[str, BaseAntiSpoofer]],
        **kwargs: Any,
    ) -> Optional[BaseAntiSpoofer]:
        if target is None:
            return None
        return cls._create(
            cls._antispoofers, target, BaseAntiSpoofer, "Anti-spoofer", **kwargs
        )

    @classmethod
    def create_aligner(
        cls, target: Union[str, BaseAligner], **kwargs: Any
    ) -> BaseAligner:
        return cls._create(cls._aligners, target, BaseAligner, "Aligner", **kwargs)

    @classmethod
    def create_embedder(
        cls, target: Union[str, BaseEmbedder], **kwargs: Any
    ) -> BaseEmbedder:
        return cls._create(cls._embedders, target, BaseEmbedder, "Embedder", **kwargs)

    @classmethod
    def create_storage(
        cls, target: Union[str, BaseStorage, Any], **kwargs: Any
    ) -> BaseStorage:
        if isinstance(target, BaseStorage):
            return target

        # Auto-detect LangChain VectorStore objects via duck-typing
        if hasattr(target, "similarity_search_by_vector") or hasattr(
            target, "similarity_search_by_vector_with_relevance_scores"
        ):
            from facetrust.backends.storage.langchain import LangChainVectorStoreAdapter

            return LangChainVectorStoreAdapter(target, **kwargs)

        if isinstance(target, str):
            if target.startswith("sqlite://"):
                prefix = "sqlite:///" if target.startswith("sqlite:///") else "sqlite://"
                db_path = target[len(prefix) :] or ":memory:"
                return cls._create(
                    cls._storages,
                    "sqlite",
                    BaseStorage,
                    "Storage",
                    db_path=db_path,
                    **kwargs,
                )
            return cls._create(cls._storages, target, BaseStorage, "Storage", **kwargs)

        raise TypeError(
            f"Invalid storage target: {type(target)}. "
            "Expected BaseStorage or LangChain VectorStore."
        )

    @classmethod
    def list_available(cls) -> Dict[str, list]:
        """Returns all registered backend identifiers."""
        cls._ensure_builtins_loaded()
        return {
            "detectors": list(cls._detectors.keys()),
            "antispoofers": list(cls._antispoofers.keys()),
            "aligners": list(cls._aligners.keys()),
            "embedders": list(cls._embedders.keys()),
            "storages": list(cls._storages.keys()),
        }
