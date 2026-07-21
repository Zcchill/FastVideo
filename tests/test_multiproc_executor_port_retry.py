# SPDX-License-Identifier: Apache-2.0
import multiprocessing as mp
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from fastvideo.worker import multiproc_executor
from fastvideo.worker.multiproc_executor import (
    MultiprocExecutor,
    UnreadyWorkerProcHandle,
    WorkerMultiprocProc,
)


class MultiprocExecutorPortRetryTest(unittest.TestCase):
    def test_executor_retries_tcpstore_address_collision(self):
        executor = object.__new__(MultiprocExecutor)
        executor.fastvideo_args = SimpleNamespace(master_port=29500)

        ports = iter((29500, 29501))
        port_hints = []

        def fake_get_open_port(port_hint):
            port_hints.append(port_hint)
            return next(ports)

        start_workers = Mock(
            side_effect=[
                RuntimeError("TCPStore failed to bind: EADDRINUSE"),
                ["ready-worker"],
            ]
        )
        with (
            patch.object(multiproc_executor, "get_open_port", fake_get_open_port),
            patch.object(multiproc_executor, "get_loopback_ip", lambda: "127.0.0.1"),
            patch.object(
                multiproc_executor,
                "get_distributed_init_method",
                lambda host, port: f"tcp://{host}:{port}",
            ),
            patch.object(executor, "_start_workers", start_workers),
        ):
            workers = executor._start_workers_with_port_retry()

        self.assertEqual(workers, ["ready-worker"])
        self.assertEqual(port_hints, [29500, None])
        self.assertEqual(
            [call.args[0] for call in start_workers.call_args_list],
            ["tcp://127.0.0.1:29500", "tcp://127.0.0.1:29501"],
        )

    def test_initialization_failure_does_not_signal_parent(self):
        ready_pipe = Mock()
        parent_process = Mock()

        with patch.object(multiproc_executor, "get_exception_traceback", lambda: "traceback"):
            WorkerMultiprocProc.report_worker_failure(
                RuntimeError("address already in use"),
                ready_pipe,
                rank=0,
                parent_process=parent_process,
            )

        ready_pipe.send.assert_called_once_with(
            {
                "status": "ERROR",
                "error": "address already in use",
                "traceback": "traceback",
                "rank": 0,
            }
        )
        parent_process.send_signal.assert_not_called()

    def test_wait_for_ready_surfaces_first_initialization_error(self):
        ready_reader, ready_writer = mp.Pipe(duplex=False)
        ready_writer.send(
            {
                "status": "ERROR",
                "error": "TCPStore EADDRINUSE",
                "traceback": "traceback",
                "rank": 0,
            }
        )
        ready_writer.close()
        handle = UnreadyWorkerProcHandle(
            proc=Mock(),
            rank=0,
            pipe=Mock(),
            ready_pipe=ready_reader,
        )

        with self.assertRaisesRegex(RuntimeError, "EADDRINUSE"):
            WorkerMultiprocProc.wait_for_ready([handle])


if __name__ == "__main__":
    unittest.main()
