import pytest
import torch

from mla import MLA, MLAConfig


MODES = ("explicit", "latent")
TOLERANCE = {"rtol": 1e-4, "atol": 1e-5}


def allocate(model, mode, x, capacity):
    return model.allocate_cache(mode, x.size(0), capacity, x.dtype, x.device)


@pytest.mark.parametrize("seed", [0, 1, 42])
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("length", [1, 17, 128])
@pytest.mark.parametrize("mode", MODES)
@torch.inference_mode()
def test_token_decode(seed, batch, length, mode):
    torch.manual_seed(seed)
    model = MLA().eval()
    x = torch.randn(batch, length, model.config.dim)
    expected = model.forward_full(x)
    cache = allocate(model, mode, x, length)
    actual = torch.cat([model.forward_chunk(token, cache) for token in x.split(1, dim=1)], dim=1)
    torch.testing.assert_close(actual, expected, **TOLERANCE)
    assert cache.length == length


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("chunks", [(17,), (5, 7, 5), (15, 1, 1)])
@torch.inference_mode()
def test_chunked_prefill(mode, chunks):
    torch.manual_seed(7)
    # Different key and value widths expose accidental assumptions about head layout.
    config = MLAConfig(dim=37, heads=3, key_dim=5, value_dim=7, kv_rank=11, q_rank=13, rope_dim=6)
    model = MLA(config).eval()
    x = torch.randn(2, 17, config.dim)
    cache = allocate(model, mode, x, 17)
    outputs = [model.forward_chunk(block, cache) for block in x.split(chunks, dim=1)]
    torch.testing.assert_close(torch.cat(outputs, dim=1), model.forward_full(x), **TOLERANCE)


@torch.inference_mode()
def test_latent_decode_bypasses_explicit_kv_projection(monkeypatch):
    torch.manual_seed(5)
    model = MLA().eval()
    x = torch.randn(1, 18, model.config.dim)
    expected = model.forward_full(x)[:, -1:]
    cache = allocate(model, "latent", x, 18)
    model.forward_chunk(x[:, :17], cache)

    def reject_expansion(*args):
        pytest.fail("latent decoding called the explicit per-head K/V projection")

    monkeypatch.setattr(model.kv_up, "forward", reject_expansion)
    monkeypatch.setattr(model, "_expand_kv", reject_expansion)
    actual = model.forward_chunk(x[:, -1:], cache)
    assert cache.length == 18
    torch.testing.assert_close(actual, expected, **TOLERANCE)


@pytest.mark.parametrize("mode", MODES)
@torch.inference_mode()
def test_storage_reset_and_overflow(mode):
    torch.manual_seed(7)
    model = MLA().eval()
    x = torch.randn(2, 5, model.config.dim)
    capacity = x.size(1)
    cache = allocate(model, mode, x, capacity)
    shapes = {"position": (2, 5, 16)}
    if mode == "explicit":
        shapes.update(keys=(2, 5, 8, 32), values=(2, 5, 8, 32))
        elements_per_token = 528
    else:
        shapes.update(latent=(2, 5, 64))
        elements_per_token = 80
    assert {name: tuple(t.shape) for name, t in cache.buffers.items()} == shapes
    bytes_per_step = x.size(0) * elements_per_token * x.element_size()
    storage_sizes = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
                     for t in cache.buffers.values()}
    assert sum(storage_sizes.values()) == cache.allocated_bytes == capacity * bytes_per_step
    assert cache.length == cache.used_bytes == 0

    model.forward_chunk(x[:, :3], cache)
    assert cache.used_bytes == 3 * bytes_per_step
    snapshot = {k: t[:, :3].clone() for k, t in cache.buffers.items()}
    invalid_inputs = (x[:, :3], x[:1, :1], x[:, :1].double(), x[:, :1, :-1])
    for invalid in invalid_inputs:
        with pytest.raises(ValueError):
            model.forward_chunk(invalid, cache)
        assert cache.length == 3
        for name, before in snapshot.items():
            assert torch.equal(before, cache.buffers[name][:, :3])
    tail = model.forward_chunk(x[:, 3:], cache)
    torch.testing.assert_close(tail, model.forward_full(x)[:, 3:], **TOLERANCE)
    assert cache.used_bytes == cache.allocated_bytes

    cache.reset()
    assert cache.length == cache.used_bytes == 0
    assert cache.allocated_bytes == capacity * bytes_per_step
    other = torch.randn_like(x[:, :2])
    fresh = allocate(model, mode, other, capacity)
    torch.testing.assert_close(model.forward_chunk(other, cache), model.forward_chunk(other, fresh),
                               rtol=0, atol=0)
    assert {t.untyped_storage().data_ptr() for t in cache.buffers.values()} == set(storage_sizes)


@pytest.mark.parametrize("kwargs", [{"rope_dim": 3}, {"kv_rank": 0}, {"heads": -1}])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        MLAConfig(**kwargs)


@pytest.mark.parametrize("mode,batch,capacity", [("explicit", 1, 0), ("latent", 0, 3), ("other", 1, 3)])
def test_invalid_allocation(mode, batch, capacity):
    with pytest.raises(ValueError):
        MLA().allocate_cache(mode, batch, capacity, torch.float32, torch.device("cpu"))
