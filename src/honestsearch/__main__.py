"""Lets `python -m honestsearch` work like the `honestsearch` command."""

import sys

from .cli import main

sys.exit(main())
