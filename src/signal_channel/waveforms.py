"""Compatibility import only. See deeptelecom.signal_channel.waveforms."""

import sys

from deeptelecom.signal_channel import waveforms as _implementation

sys.modules[__name__] = _implementation
