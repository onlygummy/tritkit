"""Normalize user-facing token and parameter counts without float rounding."""

import re

from .errors import ConfigError

_BUDGET = re.compile(r"([0-9]+)(?:\.([0-9]+))?([KMB]?)")
_SCALE = {"": 1, "K": 1_000, "M": 1_000_000, "B": 1_000_000_000}


def parse_budget(
    value: int | str, name: str, error: type[ValueError] = ConfigError
) -> int:
    """Accept positive integral counts, including decimal K/M/B notation.

    Parse the decimal fraction with integer arithmetic to avoid rounding or
    silently truncating fractional tokens/parameters. Limit string digits
    before int conversion, while keeping normal positive Python ints intact.
    """
    if type(value) is int and value > 0:
        return value
    if isinstance(value, str):
        match = _BUDGET.fullmatch(value.strip().upper())
        if match:
            whole, fraction, suffix = match.groups()
            fraction = fraction or ""
            if len(whole) <= 18 and len(fraction) <= 9:
                scale = _SCALE[suffix]
                numerator = int(whole + fraction) * scale
                count, remainder = divmod(numerator, 10 ** len(fraction))
                if count > 0 and remainder == 0:
                    return count
    raise error(f"{name} must be a positive integer or a whole count such as '20M'")
