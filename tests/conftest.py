import pytest

from tritkit.model import quantize


@pytest.fixture(autouse=True)
def _qat_off():
    """Keep the process-wide QAT flag from leaking between tests."""
    quantize.set_qat(False)
    yield
    quantize.set_qat(False)
