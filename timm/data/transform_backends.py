# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
""" Transform backends

A transform backend is the library timm's image transform ops are built on. ``create_transform`` builds the same
pipeline with any registered backend, it only talks to the :class:`BaseTransformsBackend` object returned by
:func:`get_backend`.
"""
import enum
from abc import ABC, abstractmethod
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    NamedTuple,
    Optional,
    Protocol,
    Sized,
    Tuple,
    Type,
    Union,
)

from torch.utils.data import DataLoader, Dataset

__all__ = [
    'BaseTransformsBackend',
    'LoaderAdapter',
    'TorchvisionBackend',
    'TransformBackend',
    'TransformBackendKind',
    'get_backend',
    'list_backends',
]


class TransformBackendKind(str, enum.Enum):
    """The transform backends known to ``create_transform``, a string is accepted wherever a kind is."""
    TORCHVISION = 'torchvision'


class _LoaderProtocol(Iterable[Any], Sized, Protocol):
    """What ``create_loader`` users need from a loader, the type a ``LoaderAdapter`` must wrap the DataLoader into.

    Besides iterating batches and ``len()``, they read ``sampler``, ``batch_sampler`` and ``dataset`` like on a
    DataLoader, e.g. to set the epoch (see ``PrefetchLoader`` and ``train.py``).
    """
    @property
    def sampler(self) -> Iterable[Any]:
        ...

    @property
    def batch_sampler(self) -> Optional[Iterable[Any]]:
        ...

    @property
    def dataset(self) -> Dataset:
        ...


class LoaderAdapter(NamedTuple):
    """What a backend changes in ``create_loader``.

    Attributes:
        transform: Transform applied by the dataset instead of the one ``create_transform`` built.
        collate_fn: Collate function of the DataLoader.
        wrap_loader: Wraps the DataLoader, the result is what the loader consumers iterate.
    """
    transform: Callable
    collate_fn: Callable
    wrap_loader: Callable[[DataLoader], _LoaderProtocol]


class BaseTransformsBackend(ABC):
    """Abstract base class of the transform backends.

    A backend must implement the loader hooks and the capability checks below, even when there is nothing to
    do (see :class:`TorchvisionBackend`), so that no backend silently inherits a behaviour.

    Attribute access resolves transform ops, timm's own ops (``ResizeKeepRatio``, ``MaybeToTensor``, ...)
    first and then the ops of the library they build on (``Resize``, ``Compose``, ...).

    Args:
        ops: Module with timm's transform ops for the backend.
        library: Transform library the backend builds on.
    """
    def __init__(self, ops: Any, library: Any) -> None:
        self.ops = ops
        self.library = library

    def __getattr__(self, name: str) -> Any:
        if name.startswith('_'):
            raise AttributeError(name)
        for module in (self.ops, self.library):
            try:
                attr = getattr(module, name)
            except AttributeError:
                continue
            break
        else:
            raise AttributeError(f"transform backend {self.name().value!r} has no op {name!r}")
        return attr

    @classmethod
    @abstractmethod
    def name(cls) -> TransformBackendKind:
        """Kind of the backend, the one ``get_backend`` and ``list_backends`` use."""

    @property
    @abstractmethod
    def loads_bytes(self) -> bool:
        """True if datasets must return the raw encoded image bytes, the backend decodes them in the loader."""

    @abstractmethod
    def check_supported(self, **options: Any) -> None:
        """Raise ``NotImplementedError`` if any transform option that is enabled isn't supported."""

    @abstractmethod
    def create_loader_adapter(
            self,
            transform: Any,
            batch_size: int,
            collate_fn: Optional[Callable],
    ) -> Optional[LoaderAdapter]:
        """Return what the backend changes in ``create_loader``, None if the loader works as is.

        Settings only the loader uses (e.g. batched execution) are applied here, the transforms are built by
        ``create_transform`` with the same backend config. ``create_loader`` can't apply an adapter with scheduled
        input sizes or AugMix splits, so a backend that returns one must refuse ``scheduled_batching`` and
        ``aug_splits`` in ``check_supported``.

        Args:
            transform: Transform ``create_transform`` built for the dataset.
            batch_size: Batch size of the loader.
            collate_fn: Collate function requested by the caller, None for the default.
        """


class TorchvisionBackend(BaseTransformsBackend):
    """torchvision (PIL image) transforms, the default."""

    @classmethod
    def name(cls) -> TransformBackendKind:
        return TransformBackendKind.TORCHVISION

    def __init__(self, backend_kwargs: Optional[dict] = None) -> None:
        if backend_kwargs:
            raise ValueError(f"backend='torchvision' does not accept backend_kwargs, got {backend_kwargs!r}")
        import torchvision.transforms
        from timm.data import transforms
        super().__init__(transforms, torchvision.transforms)

    @property
    def loads_bytes(self) -> bool:
        return False

    def check_supported(self, **options: Any) -> None:
        pass  # everything is supported

    def create_loader_adapter(
            self,
            transform: Any,
            batch_size: int,
            collate_fn: Optional[Callable],
    ) -> Optional[LoaderAdapter]:
        return None  # the loader works as is


_BACKENDS: Dict[TransformBackendKind, Type[BaseTransformsBackend]] = {
    TorchvisionBackend.name(): TorchvisionBackend,
}

# Backend argument type of the transform and loader factories: a kind, its name or a created backend.
TransformBackend = Union[str, TransformBackendKind, BaseTransformsBackend]


def list_backends() -> Tuple[str, ...]:
    """Return the names of all transform backends known to ``create_transform``."""
    return tuple(kind.value for kind in _BACKENDS)


def get_backend(
        backend: TransformBackend,
        backend_kwargs: Optional[dict] = None,
) -> BaseTransformsBackend:
    """Create the transform backend ``backend``, importing the library it is built on.

    Args:
        backend: Backend kind or its name, one of ``list_backends()``, or a backend that is returned as is.
        backend_kwargs: Optional backend-specific config, see the backend class,
            not accepted together with a backend instance.
    """
    if isinstance(backend, BaseTransformsBackend):
        if backend_kwargs:
            raise ValueError(f"backend_kwargs can't be set for a backend instance, got {backend_kwargs!r}")
        return backend
    try:
        kind = TransformBackendKind(backend)
    except ValueError:
        raise ValueError(f"backend must be one of {set(list_backends())}, got {backend!r}") from None
    return _BACKENDS[kind](backend_kwargs)
