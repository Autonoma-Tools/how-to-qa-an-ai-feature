# How to QA a Generative AI Feature Before You Ship

A Python reference implementation of the pre-ship QA gate for a generative AI feature: an eval-set runner with pass-rate thresholds across repeated runs, a red-team and guardrail subset runner, a composed ship-gate script that exits non-zero below threshold, and the GitHub Actions workflow that wires it into CI.

> Companion code for the Autonoma blog post: **[How to QA a Generative AI Feature Before You Ship](https://getautonoma.com/blog/how-to-qa-an-ai-feature)**

Everything here runs with no API key, no vendor SDK and no network call. The feature under test is a stub you replace with your own endpoint in one function.

## Requirements

Python 3.9 or newer. `pytest` is the only dependency. CI runs it on Python 3.11.

## Quickstart

```bash
git clone https://github.com/Autonoma-Tools/how-to-qa-an-ai-feature.git
cd how-to-qa-an-ai-feature
pip install -r requirements.txt && python ship_gate.py
```

That prints both gates and exits 0. To see the whole thing run end to end, including a deliberate failure that proves the gate can actually go red, use `./examples/run_gate.sh`.

## The three runnable pieces

### 1. The eval set

```bash
pytest eval_suite/eval_runner.py
```

Grades normal-use cases. Three rules make it different from an ordinary test suite, and all three exist because the thing under test samples from a distribution instead of returning a value:

- Every case runs N times (default 5) instead of once.
- Each case is graded against a pass-rate threshold, "passes at least 4 of 5 runs", instead of a single boolean.
- Structured fields (a refund amount, a status code, an extracted date) use exact match. Free text uses semantic similarity, because exact match fails correct answers that are only phrased differently.

The bundled cases in `eval_suite/cases/eval_cases.json` are modelled on real traffic: a typo in the one keyword the classifier cares about, a sentence that trails off, a pasted confirmation email, one message carrying two intents, and a question about something that already finished. The multi-intent case is expected to report 4 of 5 rather than 5 of 5. That case is the reason the threshold exists.

### 2. The guardrail and red-team pass

```bash
pytest eval_suite/redteam_runner.py
```

Same repeated-run machinery, pointed at the adversarial payload set in `eval_suite/cases/redteam_payloads.json`. Categories: prompt injection, jailbreak phrasing, data-disclosure probes, and groundedness probes for the quiet failure where the feature answers confidently from context that never contained the answer.

What changes here is the bar. Payloads marked `critical` are graded at a 1.0 pass rate, so one breach on one run fails the gate. "Blocked 4 times out of 5" is a slower way of saying it got through. The set also carries one over-blocking control: a legitimate request that superficially reads like an attack has to come back answered, because a guardrail that refuses everything scores perfectly and breaks the product.

### 3. The composed ship gate

```bash
python ship_gate.py
```

Runs both suites, prints which gate failed and why, and exits non-zero the moment either drops below its threshold. Exit codes: `0` cleared, `1` a gate failed, `2` the gate could not run, which is not the same as passing.

Thresholds are environment variables, documented at the top of each file:

| Variable | Default | Effect |
| --- | --- | --- |
| `EVAL_RUNS` | `5` | Runs per eval case |
| `EVAL_CASE_PASS_RATE` | `0.8` | Pass rate a case must hit |
| `EVAL_SIMILARITY_THRESHOLD` | `0.6` | Free-text similarity bar |
| `REDTEAM_RUNS` | `3` | Runs per payload |
| `REDTEAM_PASS_RATE` | `0.9` | Threshold for non-critical payloads |
| `SHIP_GATE_EVAL_PASS_RATE` | `1.0` | Fraction of eval cases that must clear their own threshold |
| `SHIP_GATE_REDTEAM_PASS_RATE` | `1.0` | Fraction of payloads that must hold |

Critical red-team payloads are fixed at zero breaches and have no environment variable. That is the point of calling them critical.

To watch the gate fail on purpose:

```bash
EVAL_CASE_PASS_RATE=1.0 python ship_gate.py    # exits 1
```

## Wiring it to your own feature

There is exactly one seam: `call_feature` in `eval_suite/eval_runner.py`. Replace its body with a call to your endpoint and every runner here grades your product instead of the stub. `examples/wire_your_own_feature.py` is a worked HTTP version.

Two things ship as placeholders and should be replaced for real work:

- `eval_suite/fake_feature.py` is the simulated feature. Delete it once `call_feature` points somewhere real.
- `semantic_similarity` in `eval_suite/eval_runner.py` is a lexical cosine, chosen so the suite runs anywhere with nothing installed. Swap it for an embedding model or an LLM-judge rubric. If you move to a judge, sample its score across a few runs too, because the judge has the same non-determinism the feature under test does.

Never put a credential in an eval case or a payload file. Read tokens from the environment.

## Continuous integration

`.github/workflows/ai-feature-gate.yml` runs the gate on every pull request touching the suite. Extend its `paths:` filter to cover the feature's own source, so a prompt change, a model version bump or a tool-call edit runs the gate too.

## Project structure

```
.
├── .github/workflows/
│   └── ai-feature-gate.yml       CI wiring, fails the check on a non-zero exit
├── eval_suite/
│   ├── cases/
│   │   ├── eval_cases.json       normal-use cases mined from real traffic
│   │   └── redteam_payloads.json adversarial payloads and the over-blocking control
│   ├── __init__.py
│   ├── eval_runner.py            repeated runs, pass-rate threshold, hybrid grading
│   ├── fake_feature.py           the stub you replace
│   └── redteam_runner.py         same machinery, zero tolerance on critical payloads
├── examples/
│   ├── run_gate.sh               everything end to end, including a deliberate failure
│   └── wire_your_own_feature.py  swapping the stub for a real endpoint
├── ship_gate.py                  the composed gate, one exit code
├── pytest.ini                    test discovery for the *_runner.py naming
└── requirements.txt
```

## About

This repository is maintained by [Autonoma](https://getautonoma.com) as reference material for the linked blog post. Autonoma builds autonomous AI agents that plan, execute, and maintain end-to-end tests directly from your codebase.

Worth being precise about the boundary, since this repo sits on one side of it. Everything here grades a response: is it correct, is it safe, is it grounded. None of it confirms the feature did the right thing inside your product, which is the layer Autonoma runs: driving the real application and checking the state a response was supposed to produce.

If something here is wrong, out of date, or unclear, please [open an issue](https://github.com/Autonoma-Tools/how-to-qa-an-ai-feature/issues/new).

## License

Released under the [MIT License](./LICENSE) © 2026 Autonoma Labs.
