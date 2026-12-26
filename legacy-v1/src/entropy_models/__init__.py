try:
    from ._CXX import pmf_to_quantized_cdf as _pmf_to_quantized_cdf
except Exception:
    _pmf_to_quantized_cdf = None

try:
    from .unbounded_ans import ubransEncoder, ubransDecoder
except Exception:
    # Bitstream coder extension is optional for training-only workflows.
    ubransEncoder = None
    ubransDecoder = None
