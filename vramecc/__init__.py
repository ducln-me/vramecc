"""Detect and repair bit flips in the weights and KV cache of PyTorch models on GPUs without ECC."""

from .shield import Event, Report, Shield, UnstableMemory, protect

__version__ = "0.2.1"
__all__ = ["protect", "Shield", "Report", "Event", "UnstableMemory", "__version__"]
