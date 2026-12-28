import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from credit_risk.service import train_service  # noqa: E402


@pytest.fixture(scope="session")
def svc():
    return train_service()


@pytest.fixture(scope="session")
def sample_cases(svc):
    """100 random applicants with their model output."""
    rows = svc.data.sample(100, random_state=42)
    return [(rows.iloc[[i]], svc.case(rows.iloc[[i]])) for i in range(len(rows))]
