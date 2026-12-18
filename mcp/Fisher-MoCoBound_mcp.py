"""MCP server for the Fisher-MoCoBound repository: bounds, MAP checks, magnitude-archive analysis and exact k-space rotation.

Run from the repository as `python mcp/Fisher-MoCoBound_mcp.py` (stdio transport). The repository root is the parent of this
folder unless the environment variable FISHER_MOCOBOUND_ROOT names another checkout."""
import sys
from pathlib import Path

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from fastmcp import FastMCP

from tools.kspace_rotation import kspace_rotation_mcp
from tools.magnitude_archives import magnitude_archives_mcp
from tools.raw3d import raw3d_mcp
from tools.simulation_cases import simulation_cases_mcp

mcp = FastMCP(name="Fisher-MoCoBound")
for _module in (simulation_cases_mcp, magnitude_archives_mcp, raw3d_mcp, kspace_rotation_mcp):
    mcp.mount(_module)   # no namespace: tool names are exposed unchanged

if __name__ == "__main__":
    mcp.run()
