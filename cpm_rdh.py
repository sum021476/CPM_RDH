"""Compatibility wrapper.

The manuscript encoder lives in cpmrd_rdh.py (exact version used for the
paper's tables). This module re-exports it under the repository's original
filename and provides encode/decode/max_capacity aliases.
"""
from cpmrd_rdh import *  # noqa: F401,F403
from cpmrd_rdh import best_embed, embed, embed_max, extract, psnr

def encode(cover, message_bits, **kw):
    """Embed and return the stego image (encoder-side mode search)."""
    return best_embed(cover, message_bits, **kw)[1]

def decode(stego):
    """Return (recovered_cover, message_bits); bit-exact."""
    return extract(stego)

def max_capacity(cover, **kw):
    """Return (stego, n_bits, message) at maximum single-pass payload."""
    return embed_max(cover, **kw)
