"""One refusal type for the synthetic negative generators: a stable reason, then optional detail."""


class GenerationRefused(ValueError):
    """A configuration, list or set that must not be used; ``reason`` is a stable token."""

    def __init__(self, reason, detail=None):
        super().__init__(reason if detail is None else f"{reason}: {detail}")
        self.reason = reason


def require(condition, reason, detail=None):
    if not condition:
        raise GenerationRefused(reason, detail)
