---
type: lesson
id: pyyaml-reads-1e-3-as-a-string
title: PyYAML reads 1e-3 as a string
kind: pitfall
status: validated
scope: [yaml, configs]
evidence: ['spec:PyYAML 6.0.3 (YAML 1.1) needs a dot and a signed exponent for a float:
    1.0e-3, 1.0e+5', 'test:labmind tests/test_config.py::test_scientific_notation_loads_as_float',
  'spec:2026-12-12 recheck, PyYAML 6.0.3 with libyaml (safe_load, FullLoader, CSafeLoader)
    and yaml/resolver.py l.177-184']
sources: []
created: '2026-12-09'
updated: '2026-12-12'
---

## Lesson
Plain PyYAML (`yaml.safe_load`, YAML 1.1) reads `1e-3` as the *string* "1e-3": in scientific notation a float
needs both a dot and a signed exponent (`1.0e-3`, `1.0e+5`). Load configs through labmind
(`labmind.config.load_config` or `loads_yaml`; command-line overrides already use it), which reads all of these as
floats, and write `1.0e-5`-style numbers in config files so that other YAML readers agree.

## When it applies (and when it does not)
- Any YAML read by code other than labmind: third-party scripts, CI jobs, notebooks.
- Not affected: labmind's loader and JSON. YAML 1.2 loaders such as ruamel.yaml were not checked (not installed
  where this was tested).
- Symptom: the failure appears far from the config. `torch.optim.SGD(..., lr="1e-3")` raises
  `TypeError: '<' not supported between instances of 'str' and 'float'`; other code may silently compare
  strings.

## Evidence
- spec: checked with PyYAML 6.0.3 on 2026-12-09, and again on 2026-12-12 with libyaml present: `yaml.safe_load`,
  `yaml.FullLoader` and `yaml.CSafeLoader` read `1e-3`, `1e5`, `2E-5` and `1.0e5` as strings and only `1.0e-3` and
  `1.0e+5` as floats; labmind 0.2.0's `loads_yaml` reads all six as floats. The source agrees: the float resolver
  in `yaml/resolver.py` (l.177-184) requires a dot, and an exponent must carry a sign (`[eE][-+][0-9]+`).
- The symptom's `TypeError` reproduced with torch 2.11.0 (2026-12-12).
- test: labmind `tests/test_config.py::test_scientific_notation_loads_as_float`.

## How to apply
- `from labmind.config import load_config` for config files, `loads_yaml` for strings.
- In configs write `lr: 1.0e-3` and `l2_coeff: 1.0e-5` (origin example: `configs/base.yaml` of the higgs
  project).
