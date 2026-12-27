"""Compatibility imports for DeepTelecom_Partial af1c173. New code uses deeptelecom."""

from importlib import import_module

from deeptelecom import signal_channel as _package

__all__ = _package.__all__


def __getattr__(name):
    if name in __all__:
        return getattr(_package, name)
    if name in ["channels", "waveforms", "sionna_adapter", "rfgpt_bridge", "separation"]:
        return import_module("deeptelecom.signal_channel." + name)
    raise AttributeError(name)
