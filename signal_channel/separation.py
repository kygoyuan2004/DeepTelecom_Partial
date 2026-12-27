"""Compatibility import only. See deeptelecom.signal_channel.separation."""

import sys

from deeptelecom.signal_channel import separation as _implementation

sys.modules[__name__] = _implementation
