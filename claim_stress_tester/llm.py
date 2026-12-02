"""Model layer for claim-stress-tester.

The model's falsification paths are the product. A reasoning model tries to falsify
each claim and returns its strongest lines of attack: the attack, what evidence would
confirm it, and which evidence ids or fired rules it targets. The engine, not a model,
then checks every path against the input and the S01-S10 findings. Any grade the model
returns is ignored.

If a call fails or the reply is unusable, a claim's paths stay None and `model_note` says
why: the error type and message, never swallowed. If no claim gets paths, the report
equals the --no-llm report apart from that note. This module never reads back into or
mutates any value the engine computed.
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import re
from typing import Any, Optional

from .engine import RULES, check_paths
from .models import ClaimResult, FalsificationPath, Report

DEFAULT_MODEL = "anthropic/claude-opus-5-5"  # reasoning is the product: default to the strongest reasoner
MODEL_ENV = "CPR_LLM_MODEL"
DEFAULT_PATHS = 3  # without --verify
EFFORTS = ("low", "medium", "high", "xhigh", "max")
DEFAULT_EFFORT = "medium"
EFFORT_ENV = "CPR_LLM_EFFORT"
_SECRET = re.compile(r"(sk-[A-Za-z0-9_-]{8,}|AIza[0-9A-Za-z_-]{20,})")


def resolve_model(model: Optional[str] = None) -> str:
    """Any litellm-routable id. Precedence: --model, then CPR_LLM_MODEL, then the default."""
    return model or os.environ.get(MODEL_ENV) or DEFAULT_MODEL


def resolve_effort(effort: Optional[str] = None) -> str:
    """Reasoning effort. Precedence: --effort, then CPR_LLM_EFFORT, then medium."""
    value = effort or os.environ.get(EFFORT_ENV) or DEFAULT_EFFORT
    if value not in EFFORTS:
        raise ValueError(f"Reasoning effort must be one of {', '.join(EFFORTS)}; got {value!r} "
                         f"(from {'--effort' if effort else EFFORT_ENV}).")
    return value


def _reasoning_kwargs(model: str, effort: str) -> dict[str, Any]:
    """Send the effort only to models litellm knows can reason; litellm maps it per provider."""
    try:
        import litellm

        with _silenced():  # litellm prints a provider banner for ids it does not know

            supported = bool(litellm.supports_reasoning(model=model))
    except Exception:
        supported = False
    return {"reasoning_effort": effort} if supported else {}


class ModelRefused(RuntimeError):
    """The provider returned no content (a refusal or an empty reply)."""


class ModelReplyError(ValueError):
    """The reply came back but holds nothing usable."""


def _clean(message: Any) -> str:
    text = " ".join(str(message).split())
    return _SECRET.sub("[redacted]", text)[:1000]


def failure_note(model: str, exc: BaseException) -> str:
    """A visible, specific note for a failed model call. Keys are redacted."""
    if isinstance(exc, ModelRefused):
        return f"model returned no content ({model}): {_clean(exc)}"
    if isinstance(exc, (ModelReplyError, json.JSONDecodeError)):
        return f"model reply unusable ({model}): {_clean(exc)}"
    return f"model call failed ({model}): {type(exc).__name__}: {_clean(exc)}"


def _usage(resp: Any) -> dict[str, int]:
    u = resp.get("usage") if hasattr(resp, "get") else getattr(resp, "usage", None)
    if u is None:
        return {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}

    def get(obj: Any, key: str) -> Any:
        return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)

    details = get(u, "completion_tokens_details")
    return {
        "input_tokens": get(u, "prompt_tokens") or 0,
        "output_tokens": get(u, "completion_tokens") or 0,
        "reasoning_tokens": (get(details, "reasoning_tokens") if details is not None else None) or 0,
    }


@contextlib.contextmanager
def _silenced():
    """litellm prints banners to stdout/stderr that corrupt JSON output. Swallow them."""
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        yield


def _call_model(prompt: str, model: str, effort: Optional[str] = None) -> tuple[str, dict[str, int]]:
    """One completion. Returns (content, usage). Raises ModelRefused on an empty reply.

    No temperature, top_p or top_k: reasoning models reject them."""
    import litellm  # lazy: --no-llm paths never import it

    kwargs = _reasoning_kwargs(model, effort) if effort else {}
    with _silenced():
        resp = litellm.completion(model=model, messages=[{"role": "user", "content": prompt}], **kwargs)
    msg = resp["choices"][0]["message"]
    content = msg.get("content") if hasattr(msg, "get") else getattr(msg, "content", None)
    if not content:
        refusal = msg.get("refusal") if hasattr(msg, "get") else getattr(msg, "refusal", None)
        raise ModelRefused(str(refusal or "empty reply"))
    return content, _usage(resp)


def build_prompt(result: ClaimResult, n_paths: int) -> str:
    c = result.claim
    evidence = [
        f"- {e.id} [{e.stance}] {e.summary} (method: {e.method}; population: {e.population or 'unspecified'}; "
        f"n: {e.n if e.n is not None else 'unspecified'}; collected: {e.collected or 'unspecified'})"
        for e in c.evidence
    ] or ["- none supplied"]
    findings = [f"- {f.rule_id} {RULES[f.rule_id]}: {f.message}" for f in result.findings] or ["- none fired"]
    return (
        "You are helping a human researcher stress-test one of their own research claims. "
        "Your job is to try to falsify it. Find the strongest reasons it could be wrong: "
        "populations or contexts where it would fail, confounds, rival explanations, "
        "measurement problems, and tensions with the evidence below.\n\n"
        "Rules:\n"
        "- Write as a single analyst. Do not role-play personas, panels or opposing voices.\n"
        "- Never invent studies, citations, statistics, quotes or data. Each path is a "
        "hypothesis to check, and 'would_confirm' says what evidence the researcher would "
        "need to collect or look up to confirm it.\n"
        "- 'targets' lists only evidence ids and rule ids from the lists below that the "
        "attack bears on. Use an empty list if it bears on none of them.\n"
        "- Do not say whether the claim is true. The researcher decides.\n\n"
        f"Claim {c.id}: {c.statement}\n"
        f"Claimed population: {c.population or 'unspecified'}\n"
        f"Stated falsification condition: {c.would_be_wrong_if or 'none stated'}\n"
        f"Stated limitations: {c.limitations or 'none stated'}\n\n"
        "Evidence:\n" + "\n".join(evidence) + "\n\n"
        "Rule-based stress findings that fired:\n" + "\n".join(findings) + "\n\n"
        f"Return the {n_paths} strongest falsification paths, strongest first, in this JSON shape:\n"
        '{"paths": [{"attack": "...", "would_confirm": "...", "targets": ["e1", "S02"]}]}'
    )


def parse_paths(text: str, n_paths: int) -> Optional[list[FalsificationPath]]:
    """Parse the model's JSON reply. Returns None if nothing usable came back."""
    m = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not m:
        return None
    data: Any = json.loads(m.group(0))
    if not isinstance(data, dict):
        return None
    out = []
    for item in (data.get("paths") or [])[:n_paths]:
        if not isinstance(item, dict):
            continue
        attack = str(item.get("attack") or "").strip()
        confirm = str(item.get("would_confirm") or "").strip()
        if not attack:
            continue
        targets = item.get("targets") or []
        if not isinstance(targets, list):
            targets = [targets]
        out.append(FalsificationPath(
            attack=attack,
            would_confirm=confirm,
            targets=tuple(dict.fromkeys(str(t).strip() for t in targets if str(t).strip())),
        ))
    return out or None


def falsify(result: ClaimResult, model: str, n_paths: int, effort: Optional[str] = None,
            usage: Optional[dict[str, int]] = None) -> list[FalsificationPath]:
    """Engine-checked paths for one claim. Raises on any failure; the caller reports it.

    `usage`, if given, is updated in place with this call's token counts."""
    text, used = _call_model(build_prompt(result, n_paths), model, effort)
    if usage is not None:
        usage["calls"] += 1
        for k, v in used.items():
            usage[k] += v
    paths = parse_paths(text, n_paths)
    if not paths:
        raise ModelReplyError("no falsification paths in the reply")
    # The engine checks every path, in every mode. The model never grades itself.
    return check_paths(result, paths)


def enrich(report: Report, model: Optional[str] = None, verify: bool = False,
           n_paths: Optional[int] = None, effort: Optional[str] = None) -> Report:
    """Return a copy of the report with engine-checked falsification paths where the model answered.

    Findings, probes and synthetic shares are copied untouched. A failed call is never
    swallowed: `model_note` carries its error type and message. If every call fails, the
    returned report equals the --no-llm report apart from `model_note`, `effort` and `usage`.
    """
    model = resolve_model(model)
    effort = resolve_effort(effort)
    sent = effort if _reasoning_kwargs(model, effort) else None
    n = n_paths if (verify and n_paths) else DEFAULT_PATHS
    out = copy.deepcopy(report)
    usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}
    failures: list[str] = []
    for r in out.results:
        try:
            r.paths = falsify(r, model, n, sent, usage)
        except Exception as exc:  # the rule-based result stands; the reason is shown
            r.paths = None
            failures.append(failure_note(model, exc))
    out.effort, out.usage = sent, usage
    if any(r.paths for r in out.results):
        out.model, out.verify = model, verify
        if failures:
            out.model_note = (f"{len(failures)} of {len(out.results)} claim(s) got no paths; "
                              f"first: {failures[0]}")
    else:
        out.model_note = failures[0] if failures else f"model call failed ({model}): no claims to send"
    return out
