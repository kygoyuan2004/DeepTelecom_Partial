"""Compatibility imports for DeepTelecom_Partial af1c173. New code uses deeptelecom."""

from importlib import import_module

from deeptelecom import agentic_gateway as _package

__all__ = _package.__all__


def __getattr__(name):
    if name in __all__:
        return getattr(_package, name)
    if name in ["allocator", "manifest_bridge", "sionna_gateway"]:
        return import_module("deeptelecom.agentic_gateway." + name)
    raise AttributeError(name)
