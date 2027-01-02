import ast
import io
import json
import os
import runpy
import shutil
import subprocess
import tokenize
import tomllib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
WRITER_ROLES = {"data", "model", "training", "geometry", "ui", "monai"}
READONLY_ROLES = {"validation", "reasoning"}
BRAIN_PATHS = {
    "brain_data": "data/brain_",
    "brain_labels": "brain_labels/",
    "brain_model": "model/brain_",
    "brain_training": "training/brain_",
    "brain_geometry": "geometry/brain_",
}
READONLY_ROLES.add("brain_validation")
ROLES = WRITER_ROLES | READONLY_ROLES | set(BRAIN_PATHS)
CONFIG_KEYS = {"model", "model_reasoning_effort", "developer_instructions"}
AGENT_KEYS = {
    "name",
    "description",
    "model",
    "model_reasoning_effort",
    "sandbox_mode",
    "developer_instructions",
}


class PilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gate = runpy.run_path(str(ROOT / ".codex/v7_gate.py"))

    def setUp(self):
        self.reference = self.metrics()
        self.cpu = self.metrics(0.25)

    def metrics(self, precision=0.24, recall=0.8, edge=0.85):
        return {
            "threshold": 0.13009999692440033,
            "subject_precision": dict.fromkeys("abcd", precision),
            "subject_recall": dict.fromkeys("abcd", recall),
            "subject_edge_recall": dict.fromkeys("abcd", edge),
        }

    def decide(self, cpu, *rows):
        return self.gate["decide"](
            self.reference, cpu, [(i * 200, row) for i, row in enumerate(rows, 1)]
        )

    def test_cpu_screen_and_review_only(self):
        self.assertEqual(self.decide(self.reference), "stop")
        self.assertEqual(self.decide(self.cpu), "pilot")
        self.assertEqual(self.decide(self.metrics(0.27, edge=0.8737)), "review")
        self.assertEqual(self.decide(self.metrics(0.2699, edge=0.9)), "pilot")
        self.assertEqual(self.decide(self.metrics(0.28, edge=0.8736)), "pilot")

    def test_no_average_can_hide_regression(self):
        for key, worse in (
            ("subject_recall", 0.79),
            ("subject_precision", 0.23),
            ("subject_edge_recall", 0.84),
        ):
            with self.subTest(metric=key):
                row = self.metrics(0.4, 0.95, 0.98)
                row[key]["a"] = worse
                self.assertEqual(self.decide(row), "stop")

    def test_bad_evidence_is_rejected(self):
        for bad in (float("nan"), float("inf"), -0.01, 1.01, True, None):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                self.decide(self.metrics(bad))
        with self.assertRaises(ValueError):
            self.decide(None)
        with self.assertRaises(ValueError):
            self.decide(dict(self.cpu, threshold=0.5))
        self.cpu["subject_recall"]["e"] = self.cpu["subject_recall"].pop("a")
        with self.assertRaises(ValueError):
            self.decide(self.cpu)
        with self.assertRaises(ValueError):
            self.gate["load_reference"](ROOT / ".codex/config.toml")

    def test_budget_and_stopping(self):
        worse = self.metrics(0.2)
        passed = self.metrics(0.3, edge=0.9)
        self.assertEqual(self.decide(self.cpu, worse), "continue")
        self.assertEqual(self.decide(self.cpu, worse, worse), "stop")
        self.assertEqual(self.decide(self.cpu, worse, self.cpu, worse), "continue")
        self.assertEqual(self.decide(*[self.cpu] * 5), "stop")
        self.assertEqual(self.decide(*[self.cpu] * 4, passed), "review")
        with self.assertRaises(ValueError):
            self.decide(self.cpu, worse, worse, passed)
        with self.assertRaises(ValueError):
            self.decide(*[self.cpu] * 6)
        with self.assertRaises(ValueError):
            self.decide(passed, self.cpu)
        for step in (0, 199, 400, 200.0):
            with self.subTest(step=step), self.assertRaises(ValueError):
                self.gate["decide"](self.reference, self.cpu, [(step, passed)])


class FleetTests(unittest.TestCase):
    def test_v7_fleet_contract(self):
        policy = tomllib.loads((ROOT / ".codex/config.toml").read_text())[
            "developer_instructions"
        ]
        for rule in (
            "frozen v4",
            "CPU",
            "one candidate",
            "200 steps",
            "800 steps",
            "27%",
            "80%",
            "37.72%",
            "87.37%",
            "fresh subjects",
            ".codex/v7_gate.py",
            "MONAI Core",
            "Auto3DSeg",
            "MONAI Label",
            "MONAI Toolkit",
            "native",
        ):
            self.assertIn(rule, policy)
        for role, rule in {
            "data": "manually corrected cervical",
            "geometry": "reference edges",
            "model": "Tversky",
            "training": "two consecutive",
            "validation": "per-subject",
            "reasoning": "falsify",
            "ui": "frozen v4",
        }.items():
            with self.subTest(role=role):
                path = ROOT / ".codex/agents" / f"veupov_{role}.toml"
                instructions = tomllib.loads(path.read_text())["developer_instructions"]
                self.assertIn("v7", instructions)
                self.assertIn(rule, instructions)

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
                if role.startswith("brain_"):
                    for rule in ("brain-only", "unknown", "research", "CPU", "patient"):
                        self.assertIn(rule, instructions)
                    for owner, prefix in BRAIN_PATHS.items():
                        for directory in ("src/veupov", "tests"):
                            self.assertEqual(f"{directory}/{prefix}" in instructions, role == owner)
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
                    self.assertIn(
                        "coordinator to dispatch veupov_reasoning", instructions
                    )

    def test_ui_role_kepler_design_contract(self):
        agent = tomllib.loads(
            (ROOT / ".codex/agents/veupov_ui.toml").read_text(encoding="utf-8")
        )
        policy = agent["developer_instructions"]
        for required in (
            "kepler/public/style.css",
            "kepler/public/app.js",
            "kepler/public/portraits.js",
            "@aliimam/icons",
            "agent profiles",
            "browser-based web interface",
            "research",
            "accessibility",
        ):
            self.assertIn(required, policy)

    def test_monai_role_contract(self):
        agent = tomllib.loads(
            (ROOT / ".codex/agents/veupov_monai.toml").read_text(encoding="utf-8")
        )
        instructions = agent["developer_instructions"]
        for required in (
            "MONAI Core",
            "CacheDataset",
            "SmartCacheDataset",
            "SlidingWindowInferer",
            "Auto3DSeg",
            "Invertd",
            "MONAI Label",
            "MONAI Toolkit",
            "license",
            "CPU",
            "src/veupov/monai/",
            "tests/monai/",
        ):
            self.assertIn(required, instructions)

    @unittest.skipUnless(shutil.which("codex"), "codex CLI not installed on PATH")
    def test_codex_discovers_fleet(self):
        with TemporaryDirectory() as tmp:
            home = Path(tmp).resolve() / "home"
            home.mkdir()
            project = home.parent / "fixture"
            config = project / ".codex"
            config.mkdir(parents=True)
            (config / "agents").mkdir()
            shutil.copyfile(ROOT / ".codex/config.toml", config / "config.toml")
            for path in (ROOT / ".codex/agents").glob("*.toml"):
                shutil.copyfile(path, config / "agents" / path.name)
            (home / "config.toml").write_text(
                f'[projects.{json.dumps(str(project))}]\ntrust_level = "trusted"\n'
            )
            prompt = json.loads(
                subprocess.check_output(
                    ["codex", "debug", "prompt-input"],
                    cwd=project,
                    env={**os.environ, "CODEX_HOME": str(home)},
                    timeout=30,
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
