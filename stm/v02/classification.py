import numpy as np
from scipy.special import softmax
from scipy.optimize import minimize_scalar

FLOOR = 1e-12
def fit_temperature(logits, labels):
    known = labels >= 0
    if not known.any():
        raise ValueError("Temperature calibration requires known classes")
    logits, labels = logits[known], labels[known]
    index = np.arange(len(labels))

    def nll(log_temperature):
        p = softmax(logits / np.exp(log_temperature), axis=1)
        return -np.log(np.maximum(p[index, labels], FLOOR)).mean()
    fit = minimize_scalar(nll, bounds=(-1.6, 1.6), method="bounded")
    return float(np.exp(fit.x))
