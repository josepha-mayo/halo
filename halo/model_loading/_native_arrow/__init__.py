"""Load the optional CPU Arrow kernel directly from the checkout."""

try:
    from ._halo_gigatoken import ArrowTokenizer as ArrowTokenizer
except ImportError:
    ArrowTokenizer = None
