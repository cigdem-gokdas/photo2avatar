import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_marketplace_points_at_the_plugin():
    market = json.loads((ROOT / ".claude-plugin" / "marketplace.json").read_text())
    (entry,) = market["plugins"]
    plugin = ROOT / entry["source"]
    manifest = json.loads((plugin / ".claude-plugin" / "plugin.json").read_text())
    assert entry["name"] == manifest["name"] == "photo2avatar"
    assert (plugin / manifest["icon"]).is_file()
    assert (plugin / "skills" / "photo-to-avatar" / "SKILL.md").is_file()


def test_mcp_config_runs_the_bundled_script():
    plugin = ROOT / "plugin"
    cfg = json.loads((plugin / ".mcp.json").read_text())["mcpServers"]["photo2avatar"]
    script = next(a for a in cfg["args"] if a.endswith(".py"))
    assert script.startswith("${CLAUDE_PLUGIN_ROOT}/")
    assert (plugin / script.removeprefix("${CLAUDE_PLUGIN_ROOT}/")).is_file()


def test_server_tools_match_the_skill_and_guide():
    src = (ROOT / "plugin" / "mcp" / "server.py").read_text()
    tools = {f.name for f in ast.walk(ast.parse(src)) if isinstance(f, ast.FunctionDef)
             and any("tool" in ast.unparse(d) for d in f.decorator_list)}
    assert tools == {"check_setup", "install", "build_avatar", "preview_avatar"}
    assert re.search(r"# dependencies = \[.*\"mcp", src)        # inline metadata for `uv run --script`
    skill = (ROOT / "plugin" / "skills" / "photo-to-avatar" / "SKILL.md").read_text()
    guide = (ROOT / "docs" / "guide.md").read_text()
    assert all(f"`{t}`" in guide for t in tools) and {"check_setup", "build_avatar", "preview_avatar"} <= {
        t for t in tools if f"`{t}" in skill}


def test_skill_frontmatter():
    text = (ROOT / "plugin" / "skills" / "photo-to-avatar" / "SKILL.md").read_text()
    head = text.split("---")[1]
    assert re.search(r"^name: photo-to-avatar$", head, re.M) and re.search(r"^description: .{50,}", head, re.M)


def test_install_docs_use_marketplace_add():
    for name in ("docs/guide.md", "docs/rehber.md"):
        text = (ROOT / name).read_text()
        assert "/plugin marketplace add cigdem-gokdas/photo2avatar" in text
        assert "/plugin install photo2avatar@photo2avatar" in text
        assert "--marketplace" not in text
