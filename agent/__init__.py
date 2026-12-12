"""The recommendation agent behind a2a_server.py (agent·A2A design): the A2A side (card, request checks, tasks,
conversations) and the brain that turns a customer's words into MCP tool calls (9-3).

The agent computes nothing itself: recommendations and scores come from our MCP server (mcp_server.py), called with
the calling site's key. It does not import the harness (serving/), only serving/keys.py for the site keys, so it can
be split off later.

Importing this package turns off the A2A SDK's old built-in tracing (it switches itself on when OpenTelemetry is
installed, as it is for the MCP SDK, and warns that it is deprecated); import it before the SDK. Setting
OTEL_INSTRUMENTATION_A2A_SDK_ENABLED=true turns it back on.
"""

import os

os.environ.setdefault("OTEL_INSTRUMENTATION_A2A_SDK_ENABLED", "false")
