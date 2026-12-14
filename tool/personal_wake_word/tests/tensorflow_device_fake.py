"""A TensorFlow-shaped device naming fake shared by the placement tests.

A device scope is written `/device:GPU:0` and every tensor placed by it reports the
canonical `/job:localhost/replica:0/task:0/device:GPU:0`; with no scope the host
device is reported (see training_execution_test_config).
"""

from contextlib import contextmanager
import re

from .training_execution_test_config import CANONICAL_HOST_DEVICE, CANONICAL_PREFIX

_SPELLING = re.compile(r"^(?:/job:localhost/replica:0/task:0)?/(?:device:)?(GPU|CPU):(\d+)$")


def canonical(spelling):
    """TensorFlow's normalization of a device scope spelling."""
    kind, index = _SPELLING.match(spelling).groups()
    return f"{CANONICAL_PREFIX}/device:{kind}:{index}"


class PlacementRuntime:
    """A device-scope stack whose reported names are canonical; no scope means the host."""

    def __init__(self):
        self.scopes = []
        self.__version__ = None

    @contextmanager
    def device(self, spelling):
        self.scopes.append(spelling)
        try:
            yield
        finally:
            self.scopes.pop()

    def current(self):
        return canonical(self.scopes[-1]) if self.scopes else CANONICAL_HOST_DEVICE


class Tensor:
    def __init__(self, device, value):
        self.device, self.value = device, value
        self.shape = value.shape

    def numpy(self):
        return self.value
