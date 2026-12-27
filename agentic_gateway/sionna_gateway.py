"""Compatibility import only. See deeptelecom.agentic_gateway.sionna_gateway."""

import sys

from deeptelecom.agentic_gateway import sionna_gateway as _implementation

if __name__ == "__main__":
    raise SystemExit(_implementation.main())

sys.modules[__name__] = _implementation
