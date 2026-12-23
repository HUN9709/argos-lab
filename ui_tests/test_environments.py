"""Drive the project environment approval dialog against an isolated Lab with local wheels."""
from base64 import urlsafe_b64encode
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from playwright.sync_api import expect, sync_playwright

from argos_research_lab.desktop import server
from argos_research_lab.runtime import TaskManager

LAB = Path(__file__).resolve().parents[1]
PIN = "datalab-fixture==1.0.0"


def fixture_wheel(wheels):
    """Small wheel with a valid RECORD and no external dependencies."""
    wheels.mkdir(parents=True, exist_ok=True)
    package = "datalab_fixture-1.0.0"
    meta = package + ".dist-info/"
    files = {"datalab_fixture/__init__.py": b"VALUE = 314\n",
             meta + "WHEEL": b"Wheel-Version: 1.0\nGenerator: Lab-Test\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
             meta + "METADATA": b"Metadata-Version: 2.1\nName: datalab-fixture\nVersion: 1.0.0\n\n"}
    with ZipFile(wheels / (package + "-py3-none-any.whl"), "w") as wheel:
        record = []
        for name, data in files.items():
            wheel.writestr(name, data)
            digest = urlsafe_b64encode(sha256(data).digest()).decode().rstrip("=")
            record.append(f"{name},sha256={digest},{len(data)}\n")
        wheel.writestr(meta + "RECORD", "".join(record) + meta + "RECORD,,\n")


class Environments(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("tempfile.tempdir", str(root)))
        self.home = root / "workspace"
        self.projects = root / "projects"
        for original, name in (("basic", "builtin"), ("basic", "custom"), ("ppo", "ppo_extra")):
            directory = self.projects / name
            shutil.copytree(LAB / "projects" / original, directory)
            manifest = directory / "manifest.json"
            declaration = json.loads(manifest.read_text("utf-8"))
            declaration["id"] = name
            manifest.write_text(json.dumps(declaration), encoding="utf-8")
            if name != "builtin":
                (directory / "requirements.txt").write_text(PIN + "\n", encoding="utf-8")
                source = directory / "algorithm.py"
                source.write_text("import datalab_fixture\nassert datalab_fixture.VALUE == 314\n"
                                  + source.read_text("utf-8"), encoding="utf-8")
        fixture_wheel(self.home / "wheels")
        httpd = self.enterContext(server(TaskManager(self.home, self.projects)))
        self.endpoint = self.enterContext(patch.object(httpd.session, "call", wraps=httpd.session.call))
        thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 5)
        self.addCleanup(httpd.shutdown)
        pw = self.enterContext(sync_playwright())
        browser = pw.chromium.launch(channel="msedge", headless=True)
        self.addCleanup(browser.close)
        self.page = browser.new_page(viewport={"width": 1350, "height": 840})
        self.errors = []
        self.page.on("pageerror", lambda msg: self.errors.append(str(msg)))
        self.page.set_default_timeout(20000)
        self.page.goto(httpd.url)
        self.page.wait_for_selector("#spark svg")

    def tearDown(self):
        self.assertEqual([], self.errors)

    def calls(self, cmd):
        return [c.args[1] for c in self.endpoint.call_args_list if c.args[0] == cmd]

    def test_code_and_offline_install_approvals_are_independent(self):
        p = self.page
        p.click('[data-pane="examples"]')
        p.select_option("#exampleProject", "builtin")
        p.click("#manageEnvironment")
        expect(p.locator("#envBadge")).to_have_text("추가 설치 없음")
        expect(p.locator("#envPlan")).to_be_hidden()
        p.click("#envClose")
        p.select_option("#exampleProject", "custom")
        p.click("#manageEnvironment")
        expect(p.locator("#envRequirements")).to_contain_text(PIN)
        expect(p.locator("#envPlan")).to_be_hidden()
        p.click("#envReview")
        expect(p.locator("#reviewDeps")).to_contain_text(PIN)
        p.click("#trust")
        expect(p.locator("#exampleEnv")).to_contain_text("환경을 준비")
        for field in ("runCheck", "exTrain"):
            expect(p.locator("#" + field)).to_be_disabled()
        p.click("#manageEnvironment")
        expect(p.locator("#envSource")).to_have_value("offline")
        expect(p.locator("#envWheelhouse")).to_contain_text("wheels")
        p.click("#envPlan")
        expect(p.locator("#envSummary")).to_contain_text(PIN)
        expect(p.locator("#envInstall")).to_be_disabled()
        p.check("#envConsent")
        p.select_option("#envSource", "pypi")
        expect(p.locator("#envInstall")).to_be_hidden()
        p.click("#envClose")
        p.click("#manageEnvironment")
        p.click("#envPlan")
        expect(p.locator("#envConsent")).not_to_be_checked()
        self.assertFalse(self.calls("env_install"))
        p.check("#envConsent")
        if os.environ.get("LAB_PREVIEW"):
            p.screenshot(path=str(Path(os.environ["LAB_PREVIEW"]) / "lab-env.png"))
        p.click("#envInstall")
        expect(p.locator("#envBadge")).to_have_text("준비 완료", timeout=90000)
        expect(p.locator("#envPackages")).to_contain_text(PIN)
        self.assertEqual(["offline", "offline"], [c["source"] for c in self.calls("env_plan")])
        install, = self.calls("env_install")
        self.assertTrue(install["confirmed"])
        p.click("#envClose")
        p.click("#runCheck")
        expect(p.locator("#exResult")).to_contain_text('"restore": true', timeout=45000)
        p.click("#exTrain")
        expect(p.locator("#exRun option")).to_have_count(1)
        p.click("#exReplay")
        expect(p.locator("#exResult")).to_contain_text("decisions")
        p.reload()
        p.wait_for_selector("#spark svg")
        p.click('[data-pane="examples"]')
        p.select_option("#exampleProject", "custom")
        expect(p.locator("#exTrain")).to_be_enabled()
        self.assertEqual(1, len(self.calls("env_install")))
        module, = (self.home / "environments" / "custom").rglob("datalab_fixture/__init__.py")
        module.write_text("VALUE = 0\n", encoding="utf-8")
        p.click("#reloadProjects")
        expect(p.locator("#exampleEnv")).to_contain_text("다시 확인 필요")
        expect(p.locator("#exReplay")).to_be_disabled()
        p.click("#manageEnvironment")
        p.click("#envPlan")
        p.check("#envConsent")
        p.click("#envInstall")
        expect(p.locator("#envBadge")).to_have_text("준비 완료", timeout=90000)
        p.click("#envClose")
        p.click("#exReplay")
        expect(p.locator("#exResult")).to_contain_text("decisions")
        self.assertEqual(2, len(self.calls("env_install")))

    def test_ppo_requires_preparation_and_refuses_stale_review(self):
        p = self.page
        p.select_option("#project", "ppo_extra")
        expect(p.locator("#studyEnv")).to_contain_text(PIN)
        expect(p.locator("#spark svg")).to_have_count(0)
        expect(p.locator("#dataset")).to_have_text("환경 준비 필요")
        expect(p.locator("#preview")).to_be_disabled()
        expect(p.locator("#train")).to_be_disabled()
        p.click("#review")
        p.click("#trust")
        expect(p.locator("#review")).to_contain_text("승인한")
        expect(p.locator("#preview")).to_be_disabled()
        p.click("#studyEnvironment")
        p.click("#envPlan")
        expect(p.locator("#envSummary")).to_contain_text("ppo_extra")
        p.set_viewport_size({"width": 390, "height": 820})
        self.assertTrue(p.locator("#envDialog").evaluate("(d)=>d.scrollWidth <= d.clientWidth + 1"))
        (self.projects / "ppo_extra" / "requirements.txt").write_text(PIN + "\n# changed\n", encoding="utf-8")
        p.check("#envConsent")
        p.click("#envInstall")
        expect(p.locator("#envStatus.error")).to_be_visible(timeout=30000)
        p.click("#envClose")
        expect(p.locator("#review")).to_have_text("프로젝트 검토")
        expect(p.locator("#preview")).to_be_disabled()
        p.select_option("#project", "shared_q")
        expect(p.locator("#studyEnv")).to_be_hidden()
        expect(p.locator("#preview")).to_be_enabled()
        p.click("#preview")
        expect(p.locator("#spark svg")).to_have_count(1)
