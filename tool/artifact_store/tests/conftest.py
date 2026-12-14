"""One SeaweedFS server per test session, emptied before every test that uses it."""

import pytest

from store_support import Workspace, seaweed_server


@pytest.fixture(scope="session")
def running_server():
    with seaweed_server() as server:
        yield server


@pytest.fixture
def server(running_server):
    running_server.empty()
    return running_server


@pytest.fixture
def workspace(tmp_path, server):
    return Workspace(tmp_path, server)
