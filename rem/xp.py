"""Array backends for the fast engine: NumPy (CPU, used by the tests) and PyTorch.

rem/fast.py is written once against the small set of operations below plus the
operations NumPy arrays and torch tensors already share (indexing, arithmetic,
`@`, `.T`, `.sum(axis)`, `.cumsum(axis)` with a positional axis).
"""
import numpy as np

try:
    import torch
except ImportError:  # the NumPy backend and the reference need no torch
    torch = None

INT64_MAX = int(np.iinfo(np.int64).max)


class NumpyBackend:
    name = "numpy"

    def array(self, a, dtype="float32"):
        return np.ascontiguousarray(a, dtype=dtype)

    def to_numpy(self, a):
        return np.asarray(a)

    def zeros(self, shape, dtype="float64"):
        return np.zeros(shape, dtype=dtype)

    def eye(self, n):
        return np.eye(n, dtype=np.float64)

    def arange(self, n):
        return np.arange(n, dtype=np.int64)

    def windows(self, z, size):
        """All length-`size` windows of a 1-D array, shape (len - size + 1, size)."""
        return np.lib.stride_tricks.sliding_window_view(z, size)

    def mean_std(self, x, eps):
        mean = x.mean(axis=1, keepdims=True)
        return mean, np.sqrt(x.var(axis=1, keepdims=True) + eps)

    def cat(self, parts):
        return np.concatenate(parts, axis=1)

    def f64(self, x):
        return x.astype(np.float64)

    def f32(self, x):
        return x.astype(np.float32)

    def clamp_min(self, x, low):
        return np.maximum(x, low)

    def order_key(self, distance, index):
        """int64 key that sorts by float32 distance, then by smaller index."""
        bits = np.ascontiguousarray(distance, dtype=np.float32).view(np.int32)
        ascending = bits ^ ((bits >> 31) & 0x7FFFFFFF)
        return (ascending.astype(np.int64) << 32) + index

    def mask_fill(self, key, mask):
        return np.where(mask, INT64_MAX, key)

    def smallest(self, key, k):
        """Column indices of the k smallest keys per row, in ascending key order."""
        part = np.argpartition(key, k - 1, axis=1)[:, :k]
        order = np.argsort(np.take_along_axis(key, part, axis=1), axis=1, kind="stable")
        return np.take_along_axis(part, order, axis=1)

    def solve(self, s, t):
        return np.linalg.solve(s, t)


class TorchBackend:
    name = "torch"

    def __init__(self, device="cuda:0"):
        assert torch is not None, "PyTorch is not installed"
        self.device = torch.device(device)

    def array(self, a, dtype="float32"):
        tensor = torch.from_numpy(np.array(a, dtype=dtype, copy=True))
        return tensor.to(self.device)

    def to_numpy(self, a):
        return a.detach().cpu().numpy()

    def zeros(self, shape, dtype="float64"):
        return torch.zeros(shape, dtype=getattr(torch, dtype), device=self.device)

    def eye(self, n):
        return torch.eye(n, dtype=torch.float64, device=self.device)

    def arange(self, n):
        return torch.arange(n, dtype=torch.int64, device=self.device)

    def windows(self, z, size):
        return z.unfold(0, size, 1)

    def mean_std(self, x, eps):
        variance, mean = torch.var_mean(x, dim=1, correction=0, keepdim=True)
        return mean, torch.sqrt(variance + eps)

    def cat(self, parts):
        return torch.cat(parts, dim=1)

    def f64(self, x):
        return x.to(torch.float64)

    def f32(self, x):
        return x.to(torch.float32)

    def clamp_min(self, x, low):
        return torch.clamp(x, min=low)

    def order_key(self, distance, index):
        bits = distance.to(torch.float32).contiguous().view(torch.int32)
        ascending = bits ^ ((bits >> 31) & 0x7FFFFFFF)
        return (ascending.to(torch.int64) << 32) + index

    def mask_fill(self, key, mask):
        return key.masked_fill(mask, INT64_MAX)

    def smallest(self, key, k):
        return key.topk(k, dim=1, largest=False, sorted=True).indices

    def solve(self, s, t):
        return torch.linalg.solve(s, t)


def get_backend(name="auto"):
    """'numpy', 'torch' (CUDA if available, else CPU), or 'auto'."""
    if name == "numpy" or (name == "auto" and torch is None):
        return NumpyBackend()
    assert torch is not None, "PyTorch is not installed"
    return TorchBackend("cuda:0" if torch.cuda.is_available() else "cpu")
