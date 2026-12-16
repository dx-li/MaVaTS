"""Allow running the MaVaTS CLI via ``python -m mavats``."""

import sys

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
