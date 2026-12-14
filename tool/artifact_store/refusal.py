"""The named refusal every command of the artifact store ends with when it cannot do what was asked."""


class Refusal(ValueError):
    """``name`` is stable; ``detail`` says what was refused and never holds a credential."""

    def __init__(self, name, detail=""):
        super().__init__(f"{name}: {detail}" if detail else name)
        self.name, self.detail = name, detail


def require(condition, name, detail=""):
    if not condition:
        raise Refusal(name, detail)
