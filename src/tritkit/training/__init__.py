"""Training loop, persistence, resources and progress reporting.

The package initializer stays free of imports on purpose: callers can import
torch-free helpers such as `identity`, `metadata` or `progress` without
loading torch through a training package import.
"""
