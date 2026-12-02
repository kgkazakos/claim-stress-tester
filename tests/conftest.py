import pytest

from claim_stress_tester import llm

REAL_REASONING_KWARGS = llm._reasoning_kwargs


@pytest.fixture(autouse=True)
def _no_capability_lookup(monkeypatch):
    """Tests never consult litellm's model list; tests of the lookup itself restore it."""
    monkeypatch.setattr(llm, "_reasoning_kwargs", lambda model, effort: {})
    monkeypatch.delenv(llm.EFFORT_ENV, raising=False)
    monkeypatch.delenv(llm.TIMEOUT_ENV, raising=False)
