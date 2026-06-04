"""Shared helpers for the spatial-reasoning experiments.

This package holds every piece of logic that is used by more than one dataset
(StepGame, SpaRTUN, ReSQ) so that nothing is copy-pasted:

  - ``common.llm``        unified vLLM + OpenAI clients with per-call token logging
  - ``common.io_utils``   jsonl / concatenated-json readers + writers
  - ``common.relations``  relation vocabulary, normalisation, JSON extraction
  - ``common.metrics``    accuracy + adaptive-switching policy evaluation
  - ``common.switching``  the trust / complexity / short-circuit / threshold core

The switching sub-package is the implementation of the paper's switching metric
(``T = 0.6F + 0.4P``, complexity ``C`` from Table 5, short-circuit cascade, and
validation-set threshold selection).
"""
