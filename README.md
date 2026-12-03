# claim-stress-tester

Test-time deliberation that tries to break a research claim before anyone else does.

CPR Phase II, Frame A (Test-Time Deliberation), tool 2. It reads a finished research claim and the evidence behind it, and surfaces the weak points and the strongest lines of attack for a researcher to weigh. It never says whether a claim is true, and it never rewrites one. The human is the epistemic ground.

## What it does

claim-stress-tester reads one or more claims, each with its supporting and disconfirming evidence, and produces two things:

1. Falsification paths from a reasoning model. Each path is a line of attack on the claim, what evidence would confirm it, and which evidence items or fired rules it targets. Paths are hypotheses to check, not evidence. They lead the output.
2. A stress profile from a deterministic engine, which verifies the paths. Ten rules (S01 to S10) check the claim against its own evidence: overreach, causal language, scope, thinness, staleness, synthetic share and more. Each finding carries a probe, a falsification question you can take back into the data or the field. The engine checks every path against these findings and the evidence ids, and labels it `anchored`, `extends` or `unanchored`. This layer runs with no model.

With `--no-llm` you get the stress profile and its probes alone. They are the cheapest way to find out whether a claim survives. An empty stress profile is not support for a claim: it only means the claim cleared these structural checks.

## Verification-chain mode

A model asked to falsify a claim can invent problems as confidently as it invents support, so the engine, not the model, checks every path's targets against the input:

- `anchored`: every target is an evidence id in the claim or a stress rule that fired.
- `extends`: no targets. A new line of attack the engine has nothing to check against. Treat it as a lead.
- `unanchored`: at least one target does not exist in the input. Treat with caution; the ids it invented are listed.

The model does not grade its own paths: any grade it returns is ignored and recomputed, and nothing it returns can change a finding. By default the tool asks for the three strongest paths. Verification-chain mode (`--verify`) asks for `--paths` of them (default 4) and traces each one to the evidence items and rules it targets, by name, so you can follow the chain back to your own input.

### Known limits

- `anchored` checks that every cited id exists in the input, not that it fits the attack. A path can cite a rule that fired but is beside its point and still be `anchored`. In a 2026-12-03 test, one path attacked dwell time and cited S07 (no falsification condition), and another attacked recruitment bias and cited S02 (causal language); both were graded `anchored`. A word-overlap check was tried and not adopted: on 16 paths it flagged 6, of which 2 were right. Read the cited rule next to the attack before relying on it.

## AI paradigm

LLM (reasoning / test-time deliberation).

Falsifying a research claim is adversarial, open-ended reasoning, not a lookup: it means imagining the populations, contexts, confounds and rival explanations under which the claim would fail, and saying what evidence would show it. A reasoning model spending deliberate test-time compute is the right fit for that search. A deterministic stress profile runs first and always, so the model attacks a claim whose structural weak points are already named, and verification-chain mode has the engine check every falsification path against the evidence the researcher actually supplied.

Run `cst paradigm` to print this at the tool level.

## No synthetic data, no Provenance Hash

claim-stress-tester produces no synthetic data. It reads claims and evidence and emits findings, probes and critique text. There is no `_cpr_synthetic` block in its export, by design: falsification paths are labelled as AI-generated, kept in their own field with the model id, and are not data about people.

It does consume evidence that may be synthetic. Each evidence item's `_cpr_synthetic` ancestry is read recursively, using the same grounding factors as `provenance-inspector`, and the claim's synthetic share is reported. Above 30% the S10 rule fires: the claim leans on synthetic evidence past the Ouroboros threshold.

## Install

```bash
python -m pip install --upgrade pip setuptools wheel
pip install -e ".[dev,ui]" --no-build-isolation
```

The reasoning layer uses `litellm`, a core dependency, so any provider works. If a model call fails or its reply is unusable, the tool keeps the deterministic stress profile and shows a note with the error type and the provider's message, in the output and on stderr.

### Choosing a model

The model is picked in this order: the `--model` flag (or the Streamlit model picker), then the `CPR_LLM_MODEL` environment variable, then the default `anthropic/claude-opus-5-5`. Reasoning is the product here, so the default is a strong reasoning model; a smaller one such as `anthropic/claude-sonnet-5-5` is cheaper and faster. Each provider needs its own key:

```bash
export ANTHROPIC_API_KEY=...   # cst run claim.json --model anthropic/claude-opus-5-5
export OPENAI_API_KEY=...      # cst run claim.json --model openai/gpt-6.2-astra
export GEMINI_API_KEY=...      # cst run claim.json --model gemini/gemini-4-carbon
ollama pull llama3.1           # cst run claim.json --model ollama/llama3.1   (local, no key)
```

Reasoning effort is set the same way: the `--effort` flag (or the Streamlit picker), then the `CPR_LLM_EFFORT` environment variable, then `medium`. The levels are `low`, `medium`, `high`, `xhigh` and `max`; `litellm` translates the level into each provider's own setting. The effort is sent only to models that reason, so a local model such as `ollama/llama3.1` gets none. A provider that does not accept a level returns an error, and the tool shows it. The export records the effort sent and the tokens used, reasoning tokens included.

Each model call has a hard time limit: `--timeout` (seconds), then `CPR_LLM_TIMEOUT`, then 300.
It is a wall-clock limit, so a provider connection that stalls while still open is cut too.
On timeout the rule-based result stands and the note says the call timed out.

### Tested models

On 2026-12-03 the ship check ran this tool once per provider with `run examples/onboarding_claim.json --verify` at the default effort (medium):

| Model | Effort | Completed | Reasoning tokens | Output tokens | Cost | Time |
|---|---|---|---|---|---|---|
| `anthropic/claude-opus-5-5` | medium | yes | 0 | 1077 | $0.025 | 12 s |
| `gemini/gemini-4-carbon` | medium | yes | 1457 | 2104 | $0.044 | 67 s |
| `openai/gpt-6.2-astra` | medium | yes | 0 | 513 | $0.024 | 18 s |

At the default effort, Opus 5.5 did no reasoning on this tool in testing: 0 reasoning tokens in all three repeats and in the check above. `--effort high` gave a small amount, 410 to 697 reasoning tokens over three repeats. GPT-6.2 Astra also reported 0 reasoning tokens at medium in this check.

In wider testing the same day, this tool was run on its main example with `anthropic/claude-opus-5-5`, `gemini/gemini-4-carbon` and `openai/gpt-6.2-astra`, as part of testing across the Frame A tools. Gemini 4 Carbon stalled for 10 to 17 minutes and returned no result on 5 of its 25 runs across those tools, about one in five. The 5-minute time limit (`--timeout`) now cuts such a call, and the rule-based result stands.

## CLI

```bash
cst run examples/onboarding_claim.json                            # falsification paths, checked by the stress profile
cst run examples/onboarding_claim.json --no-llm                   # stress profile only, no model
cst run examples/onboarding_claim.json --verify --paths 5         # verification-chain mode
cst run examples/pricing_claim.json --model openai/gpt-6.2-astra  # any litellm model id
cst run examples/onboarding_claim.json --effort high            # more reasoning (default medium)
cst run examples/onboarding_claim.json --timeout 120            # per-call time limit in seconds (default 300)
cst run examples/claims_batch.json --as-of 2026-10-31             # reference date for undated claims
cst probes examples/pricing_claim.json                            # probes only, as a fieldwork checklist
cst export examples/onboarding_claim.json -o out.json             # versioned JSON (cpr.cst.export/1)
cst paradigm                                                      # paradigm + rationale
```

`run` and `export` call a model and accept `--model`, `--effort`, `--timeout`, `--no-llm`, `--verify` and `--paths`. `probes` and `paradigm` never call a model.

## Streamlit

```bash
streamlit run claim_stress_tester/app.py
```

Frame A visual language: deep violet accent `#4f3d8f`, DM Sans and DM Mono, near-black sidebar, warm-beige controls, cream main, card rows with severity chips. The sidebar holds a model picker with Anthropic, OpenAI, Google and local Ollama presets, plus a free-text field for any litellm id. Each claim renders as a card with its synthetic share, then its falsification paths with the engine's check chips, labelled as AI output and tagged with the model id, then the stress profile that verified them.

## The stress rules

The engine is a set of textual and structural checks over a claim and its evidence, honest about being one. It is fast, reproducible and cheap, and it is not an oracle: it cannot tell whether a claim is right, only where it is exposed. Output depends only on the input. Stale evidence is measured against the claim's `date`, or `--as-of` when a claim has none, never the wall clock.

| Rule | Fires when | Severity |
|------|-----------|----------|
| S01 | The claim uses a universal ("all", "always", "never", "every", "no one") | medium |
| S02 | Causal language ("causes", "drives", "because", "reduces") with no experimental evidence | high |
| S03 | The claim's population is not among the supporting evidence populations | high |
| S04 | Fewer than 2 supporting items (high), or total n below 12 (medium) | high / medium |
| S05 | Two or more supporting items, all from one method | medium |
| S06 | Supporting evidence collected more than 24 months before the reference date | medium |
| S07 | No falsification condition (`would_be_wrong_if`) | medium |
| S08 | Disconfirming evidence whose id the limitations never mention | high |
| S09 | Intensity words ("significantly", "most", "clearly") with no statistic in the claim | low |
| S10 | Synthetic share of supporting evidence above 30% | high |

## Input format

A JSON or YAML file holding one claim, `{"claims": [...]}`, or a list of claims. `statement` is required; everything else is optional, and missing ids default to `c1`, `e1` and so on. Evidence `stance` is `supports` (the default) or `against`.

```json
{
  "id": "pricing-seat-cap",
  "statement": "Small teams churn at renewal when they hit the five-seat cap.",
  "population": "small teams",
  "date": "2026-10-01",
  "would_be_wrong_if": "Churned teams rarely reached five seats.",
  "limitations": "Exit survey response rate was low. e3 points the other way.",
  "evidence": [
    {"id": "e1", "summary": "Exit survey theme: too expensive to add people.",
     "method": "survey", "population": "small teams", "n": 61, "collected": "2023-11"},
    {"id": "e3", "summary": "Most churned teams had three seats or fewer.",
     "method": "billing analytics", "population": "small teams", "n": 412,
     "collected": "2026-08", "stance": "against"}
  ]
}
```

An evidence item may carry a `_cpr_synthetic` block from an upstream CPR tool; its ancestry feeds S10.

See `examples/` for:

- `onboarding_claim.json`: an overreaching causal claim about a wider population than the evidence covers (S01, S02, S03, S07, S09).
- `pricing_claim.json`: a single-method claim with stale evidence and disconfirming billing data left out of the limitations (S05, S06, S07, S08).
- `synthetic_grounded.json`: a claim resting mostly on synthetic interviews and a persona panel (S04, S10).
- `sound_claim.json`: a scoped, quantified claim with a falsification condition, which fires nothing.
- `claims_batch.json`: three claims in one file, including an undated one for `--as-of` (S01, S02, S04, S06, S07).

## Build

- Model-first: a reasoning model's falsification paths lead, a rule-based engine verifies every one, and the tool falls back gracefully when the model is unavailable.
- `paradigm` command, and `--no-llm` for the deterministic checks alone.
- pytest suite, CI on Python 3.10, 3.11, 3.12.
- Versioned export `cpr.cst.export/1`.

## IP

A single-model critique tool: no synthetic data produced, no agents, no orchestration, no automatic linkage to external systems. The engine checks the model's output; no model judges another.

## License

MIT.
