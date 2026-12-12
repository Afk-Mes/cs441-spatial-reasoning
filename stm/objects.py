import numpy as np

def normalize_inverse_depth(inverse):
    """Convert the model's larger-is-nearer output to smaller-is-nearer."""
    finite = inverse[np.isfinite(inverse)]
    if not finite.size:
        return np.full_like(inverse, np.nan)
    median = np.median(finite)
    q25, q75 = np.quantile(finite, (0.25, 0.75))
    scale = q75 - q25
    if scale < 1e-6:
        return np.full_like(inverse, np.nan)
    return (median - inverse) / scale
