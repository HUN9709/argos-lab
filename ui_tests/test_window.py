"""Exercise the actual research window in headless Microsoft Edge."""
import os
from pathlib import Path
import tempfile
import threading
import unittest

from playwright.sync_api import sync_playwright, expect
from unittest.mock import patch
from argos_research_lab.desktop import server
from argos_research_lab.runtime import TaskManager


class Window(unittest.TestCase):
    def test_unloaded_and_switched_replay_never_read_a_missing_policy(self):
        with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
            manager = TaskManager(Path(tmp), Path(__file__).resolve().parents[1] / "projects")
            with server(manager) as httpd:
                httpd.session.tray_enabled = True
                worker = threading.Thread(target=httpd.serve_forever, daemon=True)
                worker.start()
                try:
                    browser = pw.chromium.launch(channel="msedge", headless=True)
                    page = browser.new_page(viewport={"width": 686, "height": 850})
                    page.set_default_timeout(10000)
                    page.goto(httpd.url)
                    page.wait_for_selector("#spark svg")
                    page.click('[data-pane="report"]')
                    for control in ("run", "replay", "step", "infer", "timing", "future"):
                        expect(page.locator("#"+control)).to_be_disabled()
                    # The old handler displayed the JS exception in the shared status bar.
                    page.locator("#step").dispatch_event("input")
                    page.click('[data-pane="study"]')
                    expect(page.locator("#status.error")).to_have_count(0)
                    for count in (1, 2):
                        page.click("#train")
                        expect(page.locator("#jobs button:text('결과'):enabled")).to_have_count(count)
                    page.click('[data-pane="report"]')
                    expect(page.locator("#step")).to_be_disabled()
                    page.click("#replay")
                    expect(page.locator("#step")).to_be_enabled()
                    page.locator("#step").press("End")
                    current, total = page.inner_text("#number").split(" / ")
                    self.assertEqual(current, total)
                    self.assertGreater(int(total), 1)
                    prior = page.input_value("#run")
                    other = next(option.get_attribute("value") for option in page.locator("#run option").all()
                                 if option.get_attribute("value") != prior)
                    page.select_option("#run", other)
                    expect(page.locator("#chart svg")).to_have_count(0)
                    for field in ("trace", "number", "tiles", "metrics", "learning", "comparison"):
                        expect(page.locator("#"+field)).to_be_empty()
                    expect(page.locator("#step")).to_be_disabled()
                    with patch.object(httpd.session, "_execute", return_value={"metrics": {}}):
                        page.click("#replay")
                        expect(page.locator("#status")).to_contain_text("판단 기록")
                    expect(page.locator("#infer")).to_be_disabled()
                    page.click("#replay")
                    expect(page.locator("#learning")).to_contain_text(other)
                    expect(page.locator("#step")).to_be_enabled()
                    page.reload()
                    page.wait_for_selector("#spark svg")
                    page.locator("#step").dispatch_event("input")
                    expect(page.locator("#step")).to_be_disabled()
                    expect(page.locator("#status.error")).to_have_count(0)
                    browser.close()
                finally:
                    httpd.shutdown()
                    worker.join(5)

    def test_reopen_during_training_without_starting_another_experiment(self):
        with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
            manager = TaskManager(Path(tmp), Path(__file__).resolve().parents[1] / "projects")
            with server(manager) as httpd:
                app = httpd.session
                app.tray_enabled = True
                running = threading.Event()
                release = threading.Event()
                execute = app.studies.execute

                def delayed(*args, **kwargs):
                    running.set()
                    if not release.wait(20):
                        raise TimeoutError
                    return execute(*args, **kwargs)

                server_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
                server_thread.start()
                try:
                    browser = pw.chromium.launch(channel="msedge", headless=True)
                    page = browser.new_page()
                    page.goto(httpd.url)
                    page.wait_for_selector("#spark svg", timeout=10000)
                    page.fill("#seed", "73")
                    page.click("#preview")
                    page.wait_for_selector("#train:enabled")
                    with patch.object(app.studies, "execute", delayed):
                        page.click("#train")
                        self.assertTrue(running.wait(5))
                        serial = app.activity()["serial"]
                        page.close()
                        page = browser.new_page()
                        page.goto(httpd.url)
                        expect(page.locator("#trayNote")).to_contain_text("백그라운드")
                        expect(page.locator("#seed")).to_have_value("73")
                        self.assertEqual(serial, app.activity()["serial"])
                        release.set()
                        page.wait_for_selector("#jobs button:text('결과')", timeout=10000)
                    self.assertEqual(len(manager.registry.list()), 1)
                    page.click("#jobs button:text('결과')")
                    page.wait_for_selector("#chart svg", timeout=10000)
                    page.click("#exit")
                    server_thread.join(4)
                    self.assertFalse(server_thread.is_alive())
                    browser.close()
                finally:
                    release.set()
                    httpd.shutdown()
                    server_thread.join(4)

    def test_dashboard(self):
        with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
            manager = TaskManager(Path(tmp), Path(__file__).resolve().parents[1] / "projects")
            with server(manager) as httpd:
                worker = threading.Thread(target=httpd.serve_forever, daemon=True)
                worker.start()
                try:
                    browser = pw.chromium.launch(channel="msedge", headless=True)
                    page = browser.new_page(viewport={"width": 1380, "height": 920})
                    errors = []
                    page.on("pageerror", lambda error: errors.append(str(error)))
                    page.set_default_timeout(12000)
                    page.goto(httpd.url)
                    page.wait_for_selector("#spark svg")
                    if os.environ.get("LAB_PREVIEW"):
                        page.screenshot(path=str(Path(os.environ["LAB_PREVIEW"])/"lab08.png"), full_page=True)
                    page.click("#train")
                    page.wait_for_selector("#jobs button:text('결과')")
                    page.click("#jobs button:text('결과')")
                    page.wait_for_selector("#chart svg")
                    page.click("#infer")
                    expect(page.locator("#trace")).to_contain_text("actions")
                    page.click("#timing")
                    expect(page.locator("#trace")).to_contain_text("immediate_fixed")
                    page.click('[data-pane="batch"]')
                    page.click("#estimate")
                    page.wait_for_selector("#batchRun:enabled")
                    expect(page.locator("#status")).to_contain_text("완료")
                    page.click("#batchRun")
                    expect(page.locator("#planSummary")).to_contain_text("완료 2건", timeout=15000)
                    page.click('[data-pane="data"]')
                    page.click("#feed")
                    expect(page.locator("#query")).to_contain_text("estimated_bytes")
                    page.click('[data-pane="study"]')
                    page.select_option("#project", "ppo")
                    page.click("#review")
                    page.wait_for_selector("#sourceReview[open]")
                    page.click("#trust")
                    expect(page.locator("#review")).to_contain_text("승인한")
                    page.click('[data-pane="examples"]')
                    for name in ("basic", "linear_q"):
                        page.select_option("#exampleProject", name)
                        page.click("#codeView")
                        page.click("#trust")
                        if name == "basic":
                            page.click("#runCheck")
                            expect(page.locator("#exResult")).to_contain_text('"restore": true')
                        prev = page.locator("#exRun option").count()
                        page.click("#exTrain")
                        expect(page.locator("#exRun option")).to_have_count(prev+1)
                    page.click("#exInfer")
                    expect(page.locator("#exResult")).to_contain_text("target")
                    page.click("#exReplay")
                    expect(page.locator("#exResult")).to_contain_text("decisions")
                    page.click("#exCompare")
                    expect(page.locator("#exResult")).to_contain_text("results")
                    for width in (1366, 900, 390):
                        page.set_viewport_size({"width": width, "height": 850})
                        for pane in ("study", "batch", "data", "report", "examples"):
                            page.click('[data-pane="'+pane+'"]')
                            self.assertTrue(page.evaluate("document.documentElement.scrollWidth <= innerWidth+1"),
                                            f"horizontal overflow in {pane} at {width}")
                    self.assertEqual(errors, [])
                    browser.close()
                finally:
                    httpd.shutdown()
                    worker.join(5)
