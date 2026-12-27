"""Compatibility import only. See deeptelecom.signal_channel.rfgpt_bridge."""

import sys

from deeptelecom.signal_channel import rfgpt_bridge as _implementation

sys.modules[__name__] = _implementation
