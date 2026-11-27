"""Tests for the stdio JSON-RPC 2.0 MCP server."""

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path


class TestMcpServer(unittest.TestCase):
    def test_mcp_stdio_roundtrip(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        env = dict(os.environ)
        env["PYTHONPATH"] = str(repo_root)

        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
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
