from __future__ import annotations


class BackendError(Exception):
    """Base exception for this package."""


class BackendAbort(BackendError):
    """Raised internally when a running job is cancelled."""


class BackendClosed(BackendError):
    """Raised when submitting to a closed backend."""
