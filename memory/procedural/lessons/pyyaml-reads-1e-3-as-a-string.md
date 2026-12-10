---
type: lesson
id: pyyaml-reads-1e-3-as-a-string
title: PyYAML reads 1e-3 as a string
kind: pitfall
status: validated
scope: [yaml, configs]
evidence: ['spec:PyYAML 6.0.3 (YAML 1.1) needs a dot and a signed exponent for a float:
    1.0e-3, 1.0e+5', 'test:labmind tests/test_config.py::test_scientific_notation_loads_as_float']
sources: []
created: '2026-12-09'
updated: '2026-12-09'
---

## Lesson
Plain PyYAML (`yaml.safe_load`, YAML 1.1) reads `1e-3` as the *string* "1e-3": a float needs both a dot and a
signed exponent (`1.0e-3`, `1.0e+5`). Load configs through labmind (`labmind.config.load_config` or
`loads_yaml`; command-line overrides already use it), which reads all of these as floats, and write
`1.0e-5`-style numbers in config files so that other YAML readers agree.

## When it applies (and when it does not)
- Any YAML read by code other than labmind: third-party scripts, CI jobs, notebooks.
- Not affected: labmind's loader, JSON, YAML 1.2 loaders such as ruamel.yaml.
- Symptom: the failure appears far from the config. `torch.optim.SGD(..., lr="1e-3")` raises
  `TypeError: '<' not supported between instances of 'str' and 'float'`; other code may silently compare
  strings.

## Evidence
- spec: checked with PyYAML 6.0.3 on 2026-12-09. `yaml.safe_load` reads `1e-3`, `1e5`, `2E-5` and `1.0e5` as
  strings and only `1.0e-3` and `1.0e+5` as floats; labmind's loader reads all six as floats.
- test: labmind `tests/test_config.py::test_scientific_notation_loads_as_float`.

## How to apply
- `from labmind.config import load_config` for config files, `loads_yaml` for strings.
- In configs write `lr: 1.0e-3` and `l2_coeff: 1.0e-5` (`configs/base.yaml`).
