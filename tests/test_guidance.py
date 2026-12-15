import asyncio
import shutil
import tempfile
import unittest
from pathlib import Path

import config_loader
import guidance

CONFIG = Path(__file__).parent.parent / "config"


class GuidanceTests(unittest.TestCase):
    def test_shipped_guidance_is_valid_and_part_of_the_assembled_config(self):
        data = guidance.load(CONFIG)
        self.assertEqual(guidance.validate(data), [])
        with tempfile.TemporaryDirectory() as directory:
            shipped = Path(directory) / "config"
            shutil.copytree(CONFIG, shipped, ignore=shutil.ignore_patterns("local"))
            self.assertEqual(config_loader.load(shipped)["guidance"], data)

    def test_task_template_fills_in_the_task(self):
        data = guidance.load(CONFIG)
        text = guidance.render_task(data, "F5", "make X green", ["a.cs", "b.cs"], "./suite.sh")
        self.assertIn("make X green", text)
        self.assertIn("a.cs, b.cs", text)
        self.assertIn("./suite.sh", text)
        with self.assertRaises(KeyError):
            guidance.render_task(data, "F9", "x")

    def test_all_five_forms_exist_and_fill_in(self):
        data = guidance.load(CONFIG)
        for form in ("F1", "F2", "F3", "F4", "F5"):
            self.assertIn("job X", guidance.render_task(data, form, "job X", ["a.cs"], "./t.sh"), form)

    def test_live_text_reports_measured_speed_or_says_not_measured(self):
        text = guidance.live_text({"slots_busy": 2.0}, {"generation_tps": {"samples": 5, "avg": 60.0, "max": 95.0}}, "local", 4, 524288)
        self.assertIn("average 60, best 95", text)
        self.assertIn("now slots_busy: 2", text)
        self.assertIn("not measured yet", guidance.live_text({}, {}, "local", 4, 1))

    def test_bad_level_and_template_are_reported(self):
        problems = guidance.validate({"levels": {"a": {"reasoning_level": "huge", "temperature": 5}}, "forms": {"F1": {"template": "no placeholder"}}})
        self.assertEqual(len(problems), 3)

    def test_markdown_has_every_section(self):
        text = guidance.markdown(guidance.load(CONFIG))
        for part in ("reasoning_level", "F1 -", "F5 -", "Acceptance"):
            self.assertIn(part, text)

    def test_missing_file_gives_empty_guidance(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(guidance.load(tmp), {})

    def test_mcp_exposes_resources_and_prompt(self):
        import app
        resources = {str(item.uri) for item in asyncio.run(app.mcp.list_resources())}
        self.assertIn("broker://guidance/levels", resources)
        self.assertIn("broker://guidance/acceptance", resources)
        self.assertIn("broker://live", resources)
        prompts = {item.name for item in asyncio.run(app.mcp.list_prompts())}
        self.assertIn("agent_task", prompts)
        self.assertIn("fix it", app.agent_task("F1", "fix it", "a.py", "pytest"))


if __name__ == "__main__":
    unittest.main()
