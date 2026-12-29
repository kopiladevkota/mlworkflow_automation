"""AutoML Agent: a glass-box, conversational AutoML engine.

The same package runs in three places without modification: CPython (CLI and
library), the FastAPI/Celery server, and WebAssembly inside a browser tab.

Developed by Kopila Devkota.
"""

__version__ = "2.0.0"
__author__ = "Kopila Devkota"

from .session import Session  # noqa: E402

__all__ = ["Session", "__version__"]
