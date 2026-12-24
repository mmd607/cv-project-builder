"""Tests of the skill folder itself: metadata, links, project creation, installation."""
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parents[1]
SKILL = ROOT / "skill" / "cv-project-builder"
sys.path[:0] = [str(SKILL / "assets" / "template"), str(SKILL / "scripts"), str(ROOT)]

import install
import new_project
from cvproj.config import FORMATS, load_config

TASKS = ["classification", "detection", "segmentation", "anomaly", "tracking"]


def test_frontmatter():
    text = (SKILL / "SKILL.md").read_text(encoding="utf-8")
    meta = yaml.safe_load(text.split("---")[1])
    assert meta["name"] == SKILL.name and re.fullmatch(r"[a-z0-9-]{1,64}", meta["name"])
    assert 50 < len(meta["description"]) <= 1024
    assert text.count("\n") < 200


def test_every_link_and_reference_exists():
    files = [SKILL / "SKILL.md", *(SKILL / "references").glob("*.md")]
    linked = set()
    for f in files:
        for link in re.findall(r"\]\(([^)#]+\.md)\)", f.read_text(encoding="utf-8")):
            assert (f.parent / link).is_file(), f"{f.name} -> {link}"
            linked.add((f.parent / link).resolve())
    assert {p.resolve() for p in (SKILL / "references").glob("*.md")} <= linked


def test_config_keys_named_in_the_references_exist():
    from cvproj.config import DEFAULTS
    text = "".join(p.read_text(encoding="utf-8") for p in [SKILL / "SKILL.md", *(SKILL / "references").glob("*.md")])
    for section, key in re.findall(r"`(data|split|model|train|eval|track)\.([a-z_]+)", text):
        assert key in DEFAULTS[section], f"{section}.{key}"


@pytest.mark.parametrize("task", TASKS)
def test_created_project_has_a_valid_config_and_imports_alone(task, tmp_path):
    out = new_project.create(task, "demo", tmp_path / "demo project")
    cfg = load_config(out / "config.yaml")
    assert cfg["project"] == "demo" and cfg["task"] == task and cfg["data"]["format"] in FORMATS[task]
    code = ("import cvproj.cli as c, cvproj.check, cvproj.report; c.task_module('%s')" % task
            + ("; import cvproj.video" if task == "tracking" else ""))
    subprocess.run([sys.executable, "-B", "-c", code], cwd=out, check=True)
    assert not (out / "cvproj" / "video.py").exists() or task == "tracking"
    with pytest.raises(FileExistsError):
        new_project.create(task, "demo", out)


def test_install_does_not_overwrite_without_force(tmp_path):
    dest = install.destinations("codex", tmp_path)[0]
    assert dest == tmp_path / ".agents" / "skills" / "cv-project-builder"
    assert install.install(dest, False).startswith("installed")
    (dest / "SKILL.md").write_text("mine")
    assert install.install(dest, False).startswith("skipped") and (dest / "SKILL.md").read_text() == "mine"
    assert install.install(dest, True).startswith("installed") and (dest / "SKILL.md").read_text() != "mine"
