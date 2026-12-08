"""Working adapter example. This is a conventional control, NOT a semantic method.

Add this project's examples directory to PYTHONPATH, then set factory='candidate:Factory' and
role='candidate' to exercise the interface. Replace its implementation for research.
"""

from sembench.baseline import Factory as ConventionalFactory


class Factory(ConventionalFactory):
    pass
