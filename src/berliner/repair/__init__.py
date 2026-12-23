"""Track and isochrone repair toolkit.

This package is reserved for corrective track/isochrone processing:

- model-agnostic track repairs (duplicates, NaNs, monotonicity, age resets)
- model-agnostic isochrone repairs
- model-specific repair rules for MIST and PARSEC
- structured repair reports and provenance metadata

Adapters parse native model files, ``coordinates`` computes EEP geometry, and
``diagnostics`` performs read-only audits; repair lives here so corrective
transformations stay explicit and auditable.
"""

from __future__ import annotations

__all__: list[str] = []
