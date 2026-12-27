"""Compatibility import only. See deeptelecom.signal_channel.channels."""

import sys

from deeptelecom.signal_channel import channels as _implementation

sys.modules[__name__] = _implementation
