"""HIGGS signal/background classification (Baldi, Sadowski, Whiteson 2014) on labmind.

Modules: ``data`` (preparation, splits, feature sets), ``model`` (MLPs), ``schedules``
(learning rate and momentum), ``train`` (the training entry point), ``evaluate``
(scoring a finished run on a split; test-set use is recorded in the ledger).
"""

__version__ = "0.1.0"
