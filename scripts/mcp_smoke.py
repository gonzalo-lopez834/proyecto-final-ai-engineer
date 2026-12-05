"""Smoke-test the MCP server over real stdio: `python scripts/mcp_smoke.py`.

Starts `python -m tenant_copilot.mcp_server` as a child process and speaks raw JSON-RPC to it, the
way an MCP client does: initialize, list the tools, call both of them. Needs Redis running and
the keys in `.env` (the search embeds the query). Every stdout line must be valid JSON-RPC, so a
stray print in the server would fail this script.
"""

import json, subprocess, sys, threading, queue, time

proc = subprocess.Popen([sys.executable, "-m", "tenant_copilot.mcp_server"],
                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
out_q: queue.Queue = queue.Queue()
threading.Thread(target=lambda: [out_q.put(l) for l in proc.stdout], daemon=True).start()
err_lines: list[str] = []
threading.Thread(target=lambda: [err_lines.append(l) for l in proc.stderr], daemon=True).start()

def send(msg):
    proc.stdin.write(json.dumps(msg) + "\n"); proc.stdin.flush()

def recv(id_, timeout=90):
    end = time.time() + timeout
    while time.time() < end:
        try:
            line = out_q.get(timeout=1)
        except queue.Empty:
            continue
        msg = json.loads(line)          # every stdout line must be valid JSON-RPC
        if msg.get("id") == id_:
            return msg
    raise TimeoutError(f"no reply to {id_}; stderr: {''.join(err_lines)[-500:]}")

send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "smoke", "version": "0"}}})
r = recv(1); print("initialize ->", r["result"]["serverInfo"])
send({"jsonrpc": "2.0", "method": "notifications/initialized"})
send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
print("tools ->", [t["name"] for t in recv(2)["result"]["tools"]])
send({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "calculate_rent_adjustment", "arguments": {"rent": "350000", "index_start": "200", "index_end": "250"}}})
print("adjustment ->", recv(3)["result"]["content"][0]["text"])
send({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "search_legal_corpus", "arguments": {"query": "plazo minimo del contrato de alquiler de vivienda", "k": 3}}})
res = recv(4)["result"]
print("search is_error:", res.get("isError"), "| hits:", [(h["id"], h["status"]) for h in res["structuredContent"]["hits"]])
proc.stdin.close(); proc.wait(timeout=15)
print("exit code:", proc.returncode)
