"""What an exported classifier model must satisfy, whichever head variant produced it.

Nobody sets these values differently per variant, run or machine, so they are code,
not members of the classifier profile file. ``head_profile``
merges them into the profile document it fingerprints, so the fingerprint still covers them.
"""

# Threads of the interpreter that loads an exported model for the contract and parity checks.
INTERPRETER_THREADS = 1
# The export must hold frozen built-in operations only: no variable handling, no custom
# operation and no Flex (TensorFlow-select) operation. The order is part of the profile
# fingerprint: do not reorder.
FORBIDDEN_OPERATORS = ("VAR_HANDLE", "READ_VARIABLE", "ASSIGN_VARIABLE", "CUSTOM")
FORBIDDEN_OPERATOR_PREFIX = "Flex"


def has_forbidden_operation(operations):
    """True when an operator name of an exported model is not a frozen built-in operation."""
    return any(name in FORBIDDEN_OPERATORS or name.startswith(FORBIDDEN_OPERATOR_PREFIX)
               for name in operations)
