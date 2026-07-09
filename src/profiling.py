"""Compute-overhead helpers: parameter count + FLOPs. Used by trainer/train.py
and reusable by future experiments (e.g. trainer/gflops.py)."""
try:
    from thop import profile as _thop_profile
    THOP_AVAILABLE = True
except ImportError:
    THOP_AVAILABLE = False
import copy

def count_parameters(model, trainable_only=False):
    return sum(p.numel() for p in model.parameters() if (p.requires_grad or not trainable_only))


def compute_flops(model, sample_inputs):
    """FLOPs for a single forward. Falls back to 2*params if thop is missing or fails."""
    total_params = count_parameters(model)
    if THOP_AVAILABLE:
        try:
            flops, _ = _thop_profile(copy.deepcopy(model), inputs=tuple(sample_inputs), verbose=False)
            if flops and flops > 1000:
                return int(flops)
        except Exception as e:
            print(f"Warning: thop FLOPs failed ({e}); estimating from parameter count")
    return total_params * 2


def format_flops(flops):
    if flops is None or flops <= 0:
        return "N/A"
    if flops >= 1e9:
        return f"{flops / 1e9:.3f}G"
    if flops >= 1e6:
        return f"{flops / 1e6:.3f}M"
    if flops >= 1e3:
        return f"{flops / 1e3:.3f}K"
    return f"{flops:.0f}"
