"""Observe the runtime that reads issued feature data."""

import platform
import sys

import numpy as np


def reader_observation():
    return {'python_version': sys.version, 'numpy_version': np.__version__, 'platform': platform.system()}
