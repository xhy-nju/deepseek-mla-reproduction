from typing import TYPE_CHECKING

import torch
from torch import Tensor

if TYPE_CHECKING:
    from .layer import MLAConfig


class MLACache:
    """Preallocated history for one layer and one batch, indexed in time order."""

    def __init__(self, config: "MLAConfig", mode: str, batch_size: int, capacity: int,
                 dtype: torch.dtype, device: torch.device | str):
        if any(type(n) is not int or n <= 0 for n in (batch_size, capacity)):
            raise ValueError("batch_size and capacity must be positive integers")
        if not dtype.is_floating_point:
            raise ValueError("Cache storage requires a floating-point dtype")
        if mode not in ("explicit", "latent"):
            raise ValueError("Expected explicit or latent cache mode")
        self.config = config
        self.mode = mode
        self.batch_size = batch_size
        self.capacity = capacity
        self.length = 0
        shapes = {"position": (config.rope_dim,)}
        if mode == "explicit":
            shapes.update(keys=(config.heads, config.key_dim), values=(config.heads, config.value_dim))
        else:
            shapes["latent"] = (config.kv_rank,)
        self.buffers = {
            name: torch.empty(batch_size, capacity, *shape, dtype=dtype, device=device)
            for name, shape in shapes.items()
        }

    def reset(self) -> None:
        self.length = 0

    @property
    def used_bytes(self) -> int:
        return sum(t[:, :self.length].numel() * t.element_size() for t in self.buffers.values())

    @property
    def allocated_bytes(self) -> int:
        # Count the underlying storage once, including the unused reserved tail.
        storages = (t.untyped_storage() for t in self.buffers.values())
        return sum({(s.device, s.data_ptr()): s.nbytes() for s in storages}.values())

    def validate_append(self, x: Tensor, config: "MLAConfig") -> None:
        if self.config != config or x.size(0) != self.batch_size:
            raise ValueError("Layer dimensions and batch size must match the cache")
        position = self.buffers["position"]
        if x.dtype != position.dtype or x.device != position.device:
            raise ValueError("Input dtype and device must match the cache")
        if self.length < 0 or self.length + x.size(1) > self.capacity:
            raise ValueError("Appending this chunk would exceed the cache capacity")
