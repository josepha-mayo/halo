"""Load the optional CPU Arrow extension from the Halo checkout."""

from importlib import import_module

try:
    ArrowTokenizer = import_module(f"{__package__}._halo_gigatoken").ArrowTokenizer
except ImportError:
    ArrowTokenizer = None
