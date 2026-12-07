# Copyright 2026 German Cancer Research Center (DKFZ)
# SPDX-License-Identifier: Apache-2.0
"""``python -m laminar`` runs the command line (see :mod:`laminar.cli`; not described in the paper)."""
from .cli import main

raise SystemExit(main())
