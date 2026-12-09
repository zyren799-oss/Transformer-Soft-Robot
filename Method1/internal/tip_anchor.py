"""Quadratic tip correction for Method1 predictions only."""

import numpy as np


def anchor_tip(prediction, observed_tip):
    weights = (np.arange(1, 11, dtype=prediction.dtype) / 10) ** 2
    delta = observed_tip - prediction[:, -1]
    adjusted = prediction + weights[None, :, None] * delta[:, None, :]
    adjusted[:, -1] = observed_tip
    return adjusted
