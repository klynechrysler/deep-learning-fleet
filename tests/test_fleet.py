import ast
import io
import json
import os
import shutil
import subprocess
import tokenize
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WRITER_ROLES = {"data", "model", "training", "geometry"}
READONLY_ROLES = {"validation", "reasoning"}
ROLES = WRITER_ROLES | READONLY_ROLES
CONFIG_KEYS = {"model", "model_reasoning_effort", "developer_instructions"}
AGENT_KEYS = {
    "name",
    "description",
    "model",
    "model_reasoning_effort",
    "sandbox_mode",
    "developer_instructions",
}


class FleetTests(unittest.TestCase):
    def test_project_content_rules(self):
        files = subprocess.check_output(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            cwd=ROOT,
        )
        allowed = {"README.md", "AGENTS.md", "tests/fleet-exercise.md"}
        excluded = {
            ".venv",
            "venv",
            "node_modules",
            "vendor",
            "build",
            "dist",
            "__pycache__",
        }
        for entry in files.split(b"\0"):
            if not entry:
                continue
            path = Path(os.fsdecode(entry))
            target = ROOT / path
            if (
                excluded.intersection(path.parts)
                or target.is_symlink()
                or not target.resolve().is_relative_to(ROOT)
                or not target.is_file()
            ):
                continue
            with self.subTest(path=str(path)):
                if path.suffix.lower() in {".md", ".mdx", ".markdown"} or any(
                    part.lower() == "docs" for part in path.parts
                ):
                    self.assertIn(path.as_posix(), allowed)
                if path.suffix != ".py":
                    continue
                contents = target.read_bytes()
                self.assertFalse(
                    any(
                        token.type == tokenize.COMMENT
                        for token in tokenize.tokenize(io.BytesIO(contents).readline)
                    ),
                    "Python comments are prohibited",
                )
                tree = ast.parse(contents, filename=str(path))
                self.assertFalse(
                    any(
                        ast.get_docstring(node) is not None
                        for node in ast.walk(tree)
                        if isinstance(
                            node,
                            (
                                ast.Module,
                                ast.ClassDef,
                                ast.FunctionDef,
                                ast.AsyncFunctionDef,
                            ),
                        )
                    ),
                    "Python docstrings are prohibited",
                )

    def test_role_contracts(self):
        config = tomllib.loads(
            (ROOT / ".codex/config.toml").read_text(encoding="utf-8")
        )
        self.assertEqual(set(config.keys()), CONFIG_KEYS)
        self.assertEqual(config["model"], "gpt-6-luna")
        self.assertEqual(config["model_reasoning_effort"], "medium")
        policy = config["developer_instructions"]
        for marker in (
            "Wave 0",
            "Wave 1",
            "Wave 2",
            "Wave 3",
            "deterministic checks",
            "done check",
            "Only the coordinator dispatches veupov_reasoning",
        ):
            self.assertIn(marker, policy)

        self.assertEqual(
            {path.stem for path in (ROOT / ".codex/agents").glob("*.toml")},
            {f"veupov_{role}" for role in ROLES},
        )
        for role in ROLES:
            name = f"veupov_{role}"
            with self.subTest(agent=name):
                path = ROOT / ".codex/agents" / f"{name}.toml"
                agent = tomllib.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(set(agent.keys()), AGENT_KEYS)
                self.assertEqual(agent["name"], name)
                self.assertTrue(agent["description"].strip())
                instructions = agent["developer_instructions"]
                self.assertTrue(instructions.strip())
                self.assertIn(name, policy)
                self.assertEqual(
                    agent["model"],
                    "gpt-6.3-astra" if role == "reasoning" else "gpt-6-luna",
                )
                self.assertEqual(
                    agent["model_reasoning_effort"],
                    "high" if role == "reasoning" else "medium",
                )
                expected_sandbox = (
                    "read-only" if role in READONLY_ROLES else "workspace-write"
                )
                self.assertEqual(agent["sandbox_mode"], expected_sandbox)
                self.assertIn("Markdown", instructions)
                self.assertIn("docstrings", instructions)
                if role in WRITER_ROLES:
                    own_src = f"src/veupov/{role}/"
                    own_tests = f"tests/{role}/"
                    self.assertIn(own_src, instructions)
                    self.assertIn(own_tests, instructions)
                    for other_role in WRITER_ROLES - {role}:
                        self.assertNotIn(f"src/veupov/{other_role}/", instructions)
                        self.assertNotIn(f"tests/{other_role}/", instructions)
                if role != "reasoning":
                    self.assertIn("Required Handoff:", instructions)
                    self.assertIn("Executed Checks", instructions)
                    self.assertIn("coordinator to dispatch veupov_reasoning", instructions)

    @unittest.skipUnless(shutil.which("codex"), "codex CLI not installed on PATH")
    def test_codex_discovers_fleet(self):
        prompt = json.loads(
            subprocess.check_output(
                ["codex", "debug", "prompt-input"], cwd=ROOT, timeout=30
            )
        )
        spawn = next(
            tool
            for item in prompt
            for group in item.get("tools", [])
            if group["name"] == "collaboration"
            for tool in group["tools"]
            if tool["name"] == "spawn_agent"
        )
        catalog = spawn["parameters"]["properties"]["agent_type"]["description"]
        names = {
            line.split(":")[0] for line in catalog.splitlines() if line.endswith(": {")
        }
        for role in ROLES:
            with self.subTest(role=role):
                self.assertIn(f"veupov_{role}", names, "Missing from Codex agent tools")
        config = tomllib.loads(
            (ROOT / ".codex/config.toml").read_text(encoding="utf-8")
        )
        self.assertTrue(
            any(
                item.get("role") == "developer"
                and config["developer_instructions"].strip() in block.get("text", "")
                for item in prompt
                for block in item.get("content", [])
            ),
            "Project developer instructions were not loaded",
        )


if __name__ == "__main__":
    unittest.main()
