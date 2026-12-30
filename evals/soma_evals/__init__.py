# SPDX-License-Identifier: Apache-2.0
"""soma evals: deterministic coding/RE eval suite."""
RUNNER_VERSION = "0.1.0"
SUITE_ID = "soma-coding"
TASK_SCHEMA = "soma.eval.task/v0.1"
REPORT_SCHEMA = "soma.eval_report/0.1"
PROMPT_FORMAT = "soma.eval.prompt/v1"
SMOKE_CHARS = 12000  # prompt size (about 3.5k tokens) that fits a small model's context with room to answer
