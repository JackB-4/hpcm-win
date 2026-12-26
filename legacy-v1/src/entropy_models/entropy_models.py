import scipy.stats
import torch
import torch.nn as nn
import numpy as np

from .bound_ops import LowerBound

try:
    from ._CXX import pmf_to_quantized_cdf as _pmf_to_quantized_cdf
except Exception:
    _pmf_to_quantized_cdf = None


def _pmf_to_quantized_cdf_python(pmf, precision: int = 16):
    # Python fallback for environments where compiled _CXX is unavailable.
    total = 1 << precision
    pmf = np.asarray(pmf, dtype=np.float64)
    pmf = np.clip(pmf, 0.0, None)
    if pmf.size == 0:
        return [0, total]

    s = pmf.sum()
    if not np.isfinite(s) or s <= 0:
        pmf = np.full_like(pmf, 1.0 / pmf.size, dtype=np.float64)
    else:
        pmf = pmf / s

    scaled = pmf * total
    freq = np.floor(scaled).astype(np.int64)
    frac = scaled - freq

    # Ensure symbols have at least unit mass for valid strictly increasing CDF.
    freq[freq == 0] = 1
    over = int(freq.sum() - total)
    if over > 0:
        order = np.argsort(-freq)
        i = 0
        n = len(order)
        while over > 0 and n > 0:
            idx = order[i % n]
            if freq[idx] > 1:
                freq[idx] -= 1
                over -= 1
            i += 1
    elif over < 0:
        under = -over
        order = np.argsort(-frac)
        n = len(order)
        for i in range(under):
            freq[order[i % n]] += 1

    cdf = np.zeros(len(freq) + 1, dtype=np.int64)
    cdf[1:] = np.cumsum(freq)
    cdf[-1] = total
    cdf = np.maximum.accumulate(cdf)
    return cdf.tolist()

def pmf_to_quantized_cdf(pmf, precision: int = 16):
    if _pmf_to_quantized_cdf is not None:
        cdf = _pmf_to_quantized_cdf(pmf.tolist(), precision)
    else:
        cdf = _pmf_to_quantized_cdf_python(pmf.tolist(), precision)
    cdf = torch.IntTensor(cdf)
    return cdf

def pmf_to_cdf(pmf, tail_mass, pmf_length, max_length):
    cdf = torch.zeros(
        (len(pmf_length), max_length + 2), dtype=torch.int32, device=pmf.device
    )
    for i, p in enumerate(pmf):
        prob = torch.cat((p[: pmf_length[i]], tail_mass[i]), dim=0)
        _cdf = pmf_to_quantized_cdf(prob)
        cdf[i, : _cdf.size(0)] = _cdf
    return cdf

class generalnormalcdf(torch.autograd.Function):
    @staticmethod
    def forward(ctx, beta, y):
        ctx.absy = torch.pow(torch.abs(y),beta)
        ctx.beta = beta
        output = (1+torch.sign(y)*torch.special.gammainc(1/beta, ctx.absy))/2
        ctx.device = y.device
        return output

    @staticmethod
    def backward(ctx, grad_output):
        y = ctx.absy
        beta = ctx.beta
        y_grad = torch.exp(-y-torch.special.gammaln(1/beta))*beta/2
        return None, grad_output*y_grad

class GGM(nn.Module):
    def __init__(
        self,
        beta: float = 1.5,
        scale_bound: float = 0.12,
        likelihood_bound: float = 1e-9
    ):
        super().__init__()

        self.scale_lower_bound = LowerBound(scale_bound)
        self.likelihood_lower_bound = LowerBound(likelihood_bound)

        self.register_buffer("beta", torch.Tensor([beta]))
    
    def _cdf(self, values):
        return generalnormalcdf.apply(self.beta, values)

    def _likelihood(self, inputs, scales, means=None):
        
        half = float(0.5)
        if means is not None:
            values = inputs - means
        else:
            values = inputs
        scales = self.scale_lower_bound(scales)
        upper = self._cdf((values+half)/scales)
        lower = self._cdf((values-half)/scales)
        likelihood = upper - lower

        return likelihood

    def forward(self, inputs, scales, means=None):
        likelihood = self._likelihood(inputs, scales, means)
        likelihood = self.likelihood_lower_bound(likelihood)
        return likelihood
    
    def _standardized_quantile(self, quantile):
        return scipy.stats.gennorm.ppf(quantile, self.beta)
    
    def get_quantized_cdf(self, scale_table):
        device = scale_table.device
        scale_table = self.scale_lower_bound(scale_table)

        tail_mass = 1e-6
        multiplier = -self._standardized_quantile(tail_mass / 2)
        pmf_center = torch.ceil(scale_table * multiplier).int()
        pmf_length = 2 * pmf_center + 1
        max_length = torch.max(pmf_length).item()

        samples = torch.arange(max_length, device=device).int() - pmf_center[:, None]
        samples = samples.float()
        samples_scale = scale_table.unsqueeze(1)
        samples_scale = samples_scale.float()

        upper = self._cdf((samples+0.5) / samples_scale)
        lower = self._cdf((samples-0.5) / samples_scale)
        pmf = upper - lower

        tail_mass = lower[:, :1] + (1-upper[:,-1:])

        quantized_cdf = torch.Tensor(len(pmf_length), max_length + 2)
        quantized_cdf = pmf_to_cdf(pmf, tail_mass, pmf_length, max_length)
        offset = -pmf_center
        cdf_length = pmf_length + 2
        
        return quantized_cdf, cdf_length, offset
