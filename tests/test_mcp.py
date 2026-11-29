"""Tests for the stdio JSON-RPC 2.0 MCP server."""

import json
from io import StringIO
import os
import subprocess
import sys
import unittest
from pathlib import Path

from kernprobe.mcp import handle_jsonrpc_message, run_mcp_stdio


class TestMcpServer(unittest.TestCase):
    def test_stdio_continues_after_invalid_messages(self) -> None:
        invalid = [
            ("[]", -32600),
            ("null", -32600),
            ('{"jsonrpc":"2.0","id":1,"method":"ping","params":[]}', -32602),
            ('{"jsonrpc":"2.0","id":2,"method":"tools/call","params":"bad"}', -32602),
            ('{"jsonrpc":"2.0","id":3,"method":"ping","params":null}', -32602),
            *[(f'{{"jsonrpc":"2.0","id":1,"method":"ping","params":{{"value":{value}}}}}', -32700)
              for value in ("NaN", "Infinity", "-Infinity", "1e999")],
        ]
        goods = [json.dumps({"jsonrpc": "2.0", "id": index + 10, "method": "ping"}) for index in range(len(invalid))]
        stdin = StringIO("\n".join(line for (raw, _), good in zip(invalid, goods) for line in (raw, good)))
        stdout = StringIO()
        self.assertEqual(run_mcp_stdio(stdin, stdout), 0)
        responses = [json.loads(line) for line in stdout.getvalue().splitlines()]
        self.assertEqual(len(responses), 2 * len(invalid))
        for index, (raw, code) in enumerate(invalid):
            with self.subTest(raw=raw):
                self.assertEqual(responses[2 * index]["error"]["code"], code)
                self.assertEqual(responses[2 * index + 1], {"jsonrpc": "2.0", "id": index + 10, "result": {}})

    def test_batch_suppresses_notifications_and_enforces_session_ids(self) -> None:
        ping = {"jsonrpc": "2.0", "method": "ping"}
        initialized = {"jsonrpc": "2.0", "method": "notifications/initialized"}
        self.assertIsNone(handle_jsonrpc_message(json.dumps([ping, ping | {"params": None}, initialized])))
        stdin = StringIO("\n".join(map(json.dumps, [
            [ping | {"id": 1}, False, ping, ping | {"id": 1}, initialized | {"id": "1"}],
            [ping | {"id": value} for value in (None, True, 1.5, {}, [])],
            ping | {"id": 1},
            ping | {"id": "done"},
        ])))
        stdout = StringIO()
        run_mcp_stdio(stdin, stdout)
        mixed, invalid_ids, repeated, last = map(json.loads, stdout.getvalue().splitlines())
        self.assertEqual(mixed[0], {"jsonrpc": "2.0", "id": 1, "result": {}})
        self.assertEqual([(row["id"], row["error"]["code"]) for row in mixed[1:]],
                         [(None, -32600), (1, -32600), ("1", -32600)])
        self.assertTrue(all(row["id"] is None and row["error"]["code"] == -32600 for row in invalid_ids))
        self.assertEqual(repeated["error"]["code"], -32600)
        self.assertEqual(last["id"], "done")
        self.assertEqual(last["result"], {})

    def test_mcp_stdio_roundtrip(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        env = dict(os.environ)
        env["PYTHONPATH"] = str(repo_root)

        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
                "protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"},
            }},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "ping"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "probe_hardware", "arguments": {"device": 0}}},
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "validate_report",
                    "arguments": {"report": {"schema_version": "bad"}},
                },
            },
        ]
        stdin_payload = "\n".join(json.dumps(r) for r in requests) + "\n"
        proc = subprocess.run(
            [sys.executable, "-m", "kernprobe", "mcp"],
            input=stdin_payload,
            capture_output=True,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            text=True,
            encoding="utf-8",
            env=env,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        lines = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]
        # Notification produces no response -> 5 responses
        self.assertEqual([m["id"] for m in lines], [1, 2, 3, 4, 5])
        self.assertEqual(lines[0]["result"]["serverInfo"]["name"], "kernprobe")
        tool_names = {t["name"] for t in lines[2]["result"]["tools"]}
        self.assertEqual(
            tool_names,
            {
                "probe_hardware", "audit_kernel", "bench_kernel", "compare_reports", "validate_report", "run_selftest",
                "engine_diff", "roofline_attribution",
            },
        )
        hw_json = json.loads(lines[3]["result"]["content"][1]["text"])
        self.assertIn("devices", hw_json)
        val_json = json.loads(lines[4]["result"]["content"][1]["text"])
        self.assertFalse(val_json["valid"])


if __name__ == "__main__":
    unittest.main()
