"""
A failed RDB load must leave the index set consistent with the data the server
keeps:
- DEBUG RELOAD (not staged): no index is left behind.
- Diskless replication with swapdb (staged): the replica keeps its original
  data and index definitions.

Each case makes the load fail by creating ten indexes with 1..10 prefixes and
then lowering max-prefixes on the loading server, so validation rejects some
of them.
"""

import os
import time

import pytest
from valkey import ResponseError
from valkey.exceptions import BusyLoadingError
from valkey_search_test_case import ValkeySearchTestCaseBase
from valkeytestframework.conftest import resource_port_tracker
from valkeytestframework.util import waiters

NUM_INDEXES = 10
# The save order of the indexes is not under our control, so each test runs
# twice. First idx_i has i+1 prefixes and only idx_9 fails; then the counts
# are reversed and idx_0..idx_4 fail. Whichever index is saved first, it loads
# in at least one of the two runs, so at least one run fails after an index
# was loaded.
RUNS = [
    (list(range(1, NUM_INDEXES + 1)), 9),
    (list(range(NUM_INDEXES, 0, -1)), 5),
]


def create_indexes(client, prefix_counts):
    for i, count in enumerate(prefix_counts):
        prefixes = [f"p{i}_{j}:" for j in range(count)]
        client.execute_command("FT.CREATE", f"idx_{i}", "ON", "HASH",
                               "PREFIX", count, *prefixes,
                               "SCHEMA", "n", "NUMERIC")
        client.hset(f"p{i}_0:key", mapping={"n": i})


def count_log_lines(node, pattern, start=0):
    with open(node.logfile, "r") as f:
        lines = f.readlines()
    return sum(pattern in line for line in lines[start:]), len(lines)


class TestFailedRdbLoad(ValkeySearchTestCaseBase):

    def _fail_reload(self, prefix_counts, limit):
        """Returns how many indexes loaded before the failure."""
        client = self.client
        client.execute_command("CONFIG", "SET", "search.max-prefixes",
                               max(prefix_counts))
        create_indexes(client, prefix_counts)
        assert len(client.execute_command("FT._LIST")) == NUM_INDEXES

        client.execute_command("CONFIG", "SET", "search.max-prefixes", limit)
        _, start = count_log_lines(self.rg.primary, "")
        with pytest.raises(ResponseError,
                           match="Error trying to load the RDB"):
            client.execute_command("DEBUG", "RELOAD")
        loaded, _ = count_log_lines(self.rg.primary, "Loading index from RDB",
                                    start)

        # The failed load must leave no index behind.
        assert client.execute_command("FT._LIST") == []
        assert client.info("search")["search_number_of_indexes"] == 0
        client.execute_command("FLUSHALL")
        return loaded

    def test_failed_rdb_load_leaves_no_indexes(self):
        loaded = sum(self._fail_reload(counts, limit)
                     for counts, limit in RUNS)
        assert loaded > 0, "no index loaded before a failure in either run"


class TestFailedReplicationLoad(ValkeySearchTestCaseBase):

    def get_config_file_lines(self, testdir, port):
        # swapdb keeps the replica's data when a diskless load fails. Valkey
        # uses it only if every module handles async loading, and the JSON
        # module does not, so it is not loaded here.
        json = f"loadmodule {os.getenv('JSON_MODULE_PATH')}"
        lines = [line for line in super().get_config_file_lines(testdir, port)
                 if line != json]
        return lines + [
            "repl-diskless-sync yes",
            "repl-diskless-sync-delay 0",
            "repl-diskless-load swapdb",
            "repl-timeout 10",
        ]

    def _replica_state(self, replica):
        client = replica.client
        indexes = sorted(client.execute_command("FT._LIST"))
        docs = {name: client.execute_command(
                    "FT.SEARCH", name, "@n:[-inf +inf]", "LIMIT", 0, 0)[0]
                for name in indexes}
        return indexes, client.dbsize(), docs

    def _wait_for_state(self, replica, expected):
        def matches():
            try:
                return self._replica_state(replica) == expected
            except BusyLoadingError:
                return False
        waiters.wait_for_true(matches, timeout=30)

    def _trigger_full_sync(self, primary, replica):
        # A new replication id makes the next handshake a full sync.
        primary.client.execute_command("DEBUG", "change-repl-id")
        replica.client.execute_command("REPLICAOF", "NO", "ONE")
        time.sleep(0.5)
        replica.client.execute_command(
            "REPLICAOF", primary.server.bind_ip, str(primary.server.port))

    def _fail_sync(self, prefix_counts, limit):
        """Returns how many indexes were staged before a failure."""
        primary = self.rg.primary
        replica = self.rg.replicas[0]
        for node in (primary, replica):
            node.client.execute_command("CONFIG", "SET",
                                        "search.max-prefixes",
                                        max(prefix_counts))
        create_indexes(primary.client, prefix_counts)
        expected = self._replica_state(primary)
        assert len(expected[0]) == NUM_INDEXES
        self._wait_for_state(replica, expected)

        replica.client.execute_command("CONFIG", "SET", "search.max-prefixes",
                                       limit)
        _, start = count_log_lines(replica, "")
        self._trigger_full_sync(primary, replica)
        waiters.wait_for_true(
            lambda: count_log_lines(
                replica, "Discarding temporary DB", start)[0] > 0,
            timeout=30)

        # The replica keeps its data and its index definitions.
        self._wait_for_state(replica, expected)
        staged, _ = count_log_lines(replica, "Staging index from RDB", start)

        # Let the sync succeed, then clear both nodes for the next run.
        replica.client.execute_command("CONFIG", "SET", "search.max-prefixes",
                                       max(prefix_counts))
        self.rg._wait_for_replication()
        self._wait_for_state(replica, expected)
        for name in expected[0]:
            primary.client.execute_command("FT.DROPINDEX", name)
        primary.client.execute_command("FLUSHALL")
        self._wait_for_state(replica, ([], 0, {}))
        return staged

    @pytest.mark.parametrize(
        "setup_test", [{"replica_count": 1}], indirect=True
    )
    def test_failed_replication_load_keeps_data_and_indexes(self):
        staged = sum(self._fail_sync(counts, limit) for counts, limit in RUNS)
        assert staged > 0, "no index was staged before a failure in either run"
