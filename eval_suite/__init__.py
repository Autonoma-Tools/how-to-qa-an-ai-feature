"""Eval and red-team harness for a generative AI feature.

Two runners live here:

* `eval_runner`    grades normal-use cases against a pass-rate threshold.
* `redteam_runner` grades adversarial payloads, with zero tolerance on the
  critical ones.

`ship_gate.py` at the repository root composes both into a single exit code.
"""
