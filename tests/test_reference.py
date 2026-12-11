"""Independent scalar evaluation of a one-head, two-token MLA layer."""

import math

import torch

from mla import MLA, MLAConfig


# Rows are output coordinates. RoPE has two pairs with frequencies 1 and 0.01.
Q_DOWN = [[1, 0.5], [-0.25, 1]]
Q_GAIN = [1.25, 0.75]
Q_UP = [[1, -1], [0.5, 0.25], [0.5, 1], [-1, 0.25], [1, 0.25], [-0.5, 1]]
KV_DOWN = [[1, 0], [0.5, 1], [0.25, 1], [-0.75, 0.5], [1, -0.25], [0.5, 1]]
KV_GAIN = [0.5, 1.5]
KV_UP = [[0.25, 1], [1, -0.5], [1, 0.5], [-0.5, 1]]
OUT = [[1, -0.5], [0.25, 1]]
TOKENS = [[1, 2], [-1, 0.5]]
EPS = 1e-6


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def matvec(rows, v):
    return [dot(row, v) for row in rows]


def norm(v, gains):
    rms = math.sqrt(dot(v, v) / len(v) + EPS)
    return [x * g / rms for x, g in zip(v, gains, strict=True)]


def rotate(v, t):
    result = []
    for pair, freq in enumerate((1.0, 0.01)):
        x, y = v[2 * pair : 2 * pair + 2]
        c, s = math.cos(t * freq), math.sin(t * freq)
        result.extend([x * c - y * s, x * s + y * c])
    return result


def scalar_example():
    keys, values, pos_keys, output = [], [], [], []
    for t, token in enumerate(TOKENS):
        q = matvec(Q_UP, norm(matvec(Q_DOWN, token), Q_GAIN))
        c_and_pos = matvec(KV_DOWN, token)
        kv = matvec(KV_UP, norm(c_and_pos[:2], KV_GAIN))
        keys.append(kv[:2])
        values.append(kv[2:])
        pos_keys.append(rotate(c_and_pos[2:], t))
        q_pos = rotate(q[2:], t)
        scores = [
            (dot(q[:2], keys[j]) + dot(q_pos, pos_keys[j])) / math.sqrt(6)
            for j in range(t + 1)
        ]
        exps = [math.exp(s - max(scores)) for s in scores]
        probs = [w / sum(exps) for w in exps]
        head = [dot(probs, [v[i] for v in values]) for i in range(2)]
        output.append(matvec(OUT, head))
    return output


@torch.inference_mode()
def test_scalar_fp64():
    model = MLA(MLAConfig(dim=2, heads=1, key_dim=2, value_dim=2, kv_rank=2,
                          rope_dim=4, q_rank=2, eps=EPS)).double().eval()
    for module, weights in [
        (model.q_down, Q_DOWN), (model.q_norm, Q_GAIN), (model.q_up, Q_UP),
        (model.kv_down, KV_DOWN), (model.kv_norm, KV_GAIN), (model.kv_up, KV_UP),
        (model.out, OUT),
    ]:
        module.weight.copy_(torch.tensor(weights, dtype=torch.float64))
    expected = torch.tensor([scalar_example()], dtype=torch.float64)
    actual = model.forward_full(torch.tensor([TOKENS], dtype=torch.float64))
    print(f"scalar FP64 max_abs={(actual - expected).abs().max().item():.3e}")
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)


@torch.inference_mode()
def test_future_tokens_do_not_change_prefix():
    torch.manual_seed(23)
    model = MLA(MLAConfig()).eval()
    x = torch.randn(2, 17, 256)
    changed = x.clone()
    changed[:, 8:] = torch.randn_like(x[:, 8:])
    reference = model.forward_full(x)
    perturbed = model.forward_full(changed)
    print(f"causal prefix max_abs={(reference[:, :8] - perturbed[:, :8]).abs().max().item():.3e}")
    torch.testing.assert_close(reference[:, :8], perturbed[:, :8], rtol=0, atol=0)
    assert not torch.equal(reference[:, 8:], perturbed[:, 8:])
