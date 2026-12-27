"""Compatibility import only. See deeptelecom.agentic_gateway.manifest_bridge."""

import sys

from deeptelecom.agentic_gateway import manifest_bridge as _implementation

sys.modules[__name__] = _implementation
