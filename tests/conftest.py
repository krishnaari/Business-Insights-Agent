import os
import tempfile
from pathlib import Path

import pytest

# Build an isolated synthetic database for the test session, before bia is imported.
_TMP = Path(tempfile.mkdtemp(prefix="bia-test-"))
os.environ["BIA_DB_PATH"] = str(_TMP / "test.db")
os.environ["BIA_REPORTS_DIR"] = str(_TMP / "reports")
os.environ["BIA_LLM_BACKEND"] = "offline"


@pytest.fixture(scope="session", autouse=True)
def warehouse():
    from bia import synth
    return synth.build()
