"""Run the MCP server over stdio: `python -m tenant_copilot.mcp_server`."""

from tenant_copilot.mcp_server.server import create_server

create_server().run()
