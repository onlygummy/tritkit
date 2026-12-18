"""Exception hierarchy for tritkit.

Every error the library raises on purpose inherits from `TritkitError`, so a
caller can catch one type. Where the problem is really a bad value or a
runtime failure, the class also inherits the matching built-in exception so
ordinary Python error handling keeps working.
"""


class TritkitError(Exception):
    """Base class for every error raised by tritkit."""


class ConfigError(TritkitError, ValueError):
    """A configuration value is invalid or inconsistent."""


class DataError(TritkitError, ValueError):
    """Input files are missing, unreadable, or hold no usable records."""


class DetectionError(DataError):
    """The input matched no mode tritkit can train."""


class CheckpointError(TritkitError, RuntimeError):
    """A checkpoint is missing, unreadable, or inconsistent."""


class ExportError(TritkitError, RuntimeError):
    """An export to GGUF or ONNX failed."""


class OutOfMemoryError(TritkitError, RuntimeError):
    """The machine ran out of memory; state is saved and a rerun resumes."""
