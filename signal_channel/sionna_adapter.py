"""Compatibility import only. See deeptelecom.signal_channel.sionna_adapter."""

import sys

from deeptelecom.signal_channel import sionna_adapter as _implementation

sys.modules[__name__] = _implementation
