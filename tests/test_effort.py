"""Reasoning effort, token usage and visible model errors."""

import json
import sys
import types

import pytest
from click.testing import CliRunner

from claim_stress_tester import llm
from claim_stress_tester.cli import main
from claim_stress_tester.engine import analyze
from claim_stress_tester.io import render_text, to_export

from conftest import REAL_REASONING_KWARGS

CLAIM = {
    "id": "c1",
    "statement": "Every admin abandons setup because of the import step.",
    "population": "admins",
    "evidence": [{"id": "e1", "summary": "Interviews", "method": "interview", "population": "admins", "n": 6}],
}
REPLY = json.dumps({"paths": [{"attack": "Admins with no legacy data", "would_confirm": "Setup funnel",
                               "targets": ["e1", "S01"]}]})


class FakeResponse(dict):
    def __init__(self, content, usage=None, refusal=None):
        super().__init__(choices=[{"message": {"content": content, "refusal": refusal}}], usage=usage)


def fake_litellm(monkeypatch, reasoning=True, content=REPLY, usage=None, exc=None, refusal=None):
    """Install a stand-in litellm module and record every completion call's kwargs."""
    calls = []

    def completion(**kwargs):
        calls.append(kwargs)
        if exc:
            raise exc
        return FakeResponse(content, usage, refusal)

    mod = types.SimpleNamespace(completion=completion, supports_reasoning=lambda model: reasoning)
    monkeypatch.setitem(sys.modules, "litellm", mod)
    monkeypatch.setattr(llm, "_reasoning_kwargs", REAL_REASONING_KWARGS)
    return calls


USAGE = {"prompt_tokens": 120, "completion_tokens": 900,
         "completion_tokens_details": {"reasoning_tokens": 600}}


def test_effort_is_sent_to_a_reasoning_model(monkeypatch):
    calls = fake_litellm(monkeypatch, reasoning=True, usage=USAGE)
    report = llm.enrich(analyze(CLAIM), model="anthropic/claude-opus-5-5")
    assert calls[0]["reasoning_effort"] == "medium"
    assert report.effort == "medium"


def test_effort_is_omitted_for_a_model_that_does_not_reason(monkeypatch):
    calls = fake_litellm(monkeypatch, reasoning=False, usage=USAGE)
    report = llm.enrich(analyze(CLAIM), model="ollama/llama3.1", effort="low")
    assert "reasoning_effort" not in calls[0]
    assert report.effort is None


def test_capability_lookup_failure_means_no_effort(monkeypatch):
    fake_litellm(monkeypatch)

    def broken(model):
        raise RuntimeError("unknown model")

    monkeypatch.setattr(sys.modules["litellm"], "supports_reasoning", broken)
    assert REAL_REASONING_KWARGS("x/y", "high") == {}


def test_no_sampling_parameters_are_ever_sent(monkeypatch):
    calls = fake_litellm(monkeypatch, usage=USAGE)
    llm.enrich(analyze(CLAIM), model="openai/gpt-6.2-astra", verify=True, n_paths=4, effort="max")
    assert calls and all(not ({"temperature", "top_p", "top_k"} & set(c)) for c in calls)
    assert all(c.get("max_tokens", 32000) >= 32000 for c in calls)


def test_effort_precedence_flag_then_env_then_default(monkeypatch):
    assert llm.resolve_effort() == "medium"
    monkeypatch.setenv("CPR_LLM_EFFORT", "low")
    assert llm.resolve_effort() == "low"
    assert llm.resolve_effort("medium") == "medium"


def test_invalid_env_effort_is_a_clear_error(monkeypatch):
    monkeypatch.setenv("CPR_LLM_EFFORT", "extreme")
    with pytest.raises(ValueError, match="CPR_LLM_EFFORT"):
        llm.resolve_effort()


def test_reasoning_tokens_reach_the_export_and_text(monkeypatch):
    fake_litellm(monkeypatch, usage=USAGE)
    report = llm.enrich(analyze(CLAIM), model="anthropic/claude-opus-5-5", effort="medium")
    exported = to_export(report)["report"]
    assert exported["effort"] == "medium"
    assert exported["usage"] == {"calls": 1, "input_tokens": 120, "output_tokens": 900, "reasoning_tokens": 600}
    assert "effort medium" in render_text(report) and "600 reasoning tokens" in render_text(report)


def test_missing_reasoning_detail_counts_as_zero(monkeypatch):
    fake_litellm(monkeypatch, usage={"prompt_tokens": 5, "completion_tokens": 7, "completion_tokens_details": None})
    report = llm.enrich(analyze(CLAIM), model="x/y")
    assert report.usage["reasoning_tokens"] == 0


def _without_model_fields(report):
    d = report.to_dict()
    for k in ("model_note", "effort", "usage"):
        d.pop(k)
    return d


def test_provider_error_is_shown_with_type_and_message(monkeypatch):
    err = ValueError("claude-opus-5-5 does not support temperature=0.2")
    fake_litellm(monkeypatch, exc=err)
    report = llm.enrich(analyze(CLAIM), model="anthropic/claude-opus-5-5")
    assert report.model_note == ("model call failed (anthropic/claude-opus-5-5): ValueError: "
                                 "claude-opus-5-5 does not support temperature=0.2")
    assert _without_model_fields(report) == _without_model_fields(analyze(CLAIM))


def test_refusal_is_shown(monkeypatch):
    fake_litellm(monkeypatch, content=None, refusal="reasoning_extraction")
    report = llm.enrich(analyze(CLAIM), model="x/y")
    assert report.model_note == "model returned no content (x/y): reasoning_extraction"


def test_keys_are_redacted_and_note_is_one_short_line(monkeypatch):
    msg = "bad key sk-ant-api03-abcdefghijkl and AIzaSyA1234567890abcdefghijklmn\n" + "x" * 1500
    fake_litellm(monkeypatch, exc=RuntimeError(msg))
    note = llm.enrich(analyze(CLAIM), model="x/y").model_note
    assert "sk-ant" not in note and "AIza" not in note and "[redacted]" in note
    assert "\n" not in note
    assert len(note) <= len("model call failed (x/y): RuntimeError: ") + 1000


def test_partial_failure_is_reported(monkeypatch):
    two = {"claims": [CLAIM, dict(CLAIM, id="c2")]}
    replies = iter([(REPLY, {"input_tokens": 1, "output_tokens": 1, "reasoning_tokens": 0})])

    def flaky(prompt, model, effort=None):
        try:
            return next(replies)
        except StopIteration:
            raise TimeoutError("read timed out") from None

    monkeypatch.setattr(llm, "_call_model", flaky)
    report = llm.enrich(analyze(two), model="x/y")
    assert report.model == "x/y"
    assert report.model_note == "1 of 2 claim(s) got no paths; first: model call failed (x/y): TimeoutError: read timed out"
    assert "Note: 1 of 2 claim(s)" in render_text(report)


def test_cli_effort_flag_and_stderr_note(tmp_path, monkeypatch):
    p = tmp_path / "claim.json"
    p.write_text(json.dumps(CLAIM))
    calls = fake_litellm(monkeypatch, exc=RuntimeError("no key"))
    r = CliRunner().invoke(main, ["run", str(p), "--model", "a/b", "--effort", "low", "--format", "json"])
    assert r.exit_code == 0
    assert calls[0]["reasoning_effort"] == "low"
    assert "Note: model call failed (a/b): RuntimeError: no key" in r.stderr
    assert json.loads(r.stdout)["report"]["model_note"].startswith("model call failed")


def test_cli_rejects_an_unknown_effort(tmp_path):
    p = tmp_path / "claim.json"
    p.write_text(json.dumps(CLAIM))
    r = CliRunner().invoke(main, ["run", str(p), "--effort", "extreme"])
    assert r.exit_code != 0 and "extreme" in r.output


def test_no_llm_records_no_effort(tmp_path):
    p = tmp_path / "claim.json"
    p.write_text(json.dumps(CLAIM))
    r = CliRunner().invoke(main, ["run", str(p), "--no-llm", "--format", "json"])
    rep = json.loads(r.stdout)["report"]
    assert rep["effort"] is None and rep["usage"] is None
