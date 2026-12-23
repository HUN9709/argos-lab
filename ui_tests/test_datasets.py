"""Exercise the Dataset Manager screen in Edge with an isolated local workspace."""
from contextlib import contextmanager
from pathlib import Path
import json
import os
import tempfile
from threading import Thread
import unittest

from playwright.sync_api import expect, sync_playwright

from argos_research_lab.desktop import server
from argos_research_lab.runtime import TaskManager


class Datasets(unittest.TestCase):
    def setUp(self):
        self.errors = []
        self.calls = []
        home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.http = self.enterContext(server(TaskManager(home, Path(__file__).resolve().parents[1] / "projects")))
        self.http.session.collection._open = self.quotes
        thread = Thread(target=self.http.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 5)
        self.addCleanup(self.http.shutdown)
        pw = self.enterContext(sync_playwright())
        browser = pw.chromium.launch(channel="msedge", headless=True)
        self.addCleanup(browser.close)
        self.page = p = browser.new_page(viewport={"width": 1380, "height": 940})
        p.on("pageerror", lambda msg: self.errors.append(str(msg)))
        p.set_default_timeout(16000)
        p.goto(self.http.url.replace("/#", "/datasets#"))
        p.wait_for_selector("#feed")

    @contextmanager
    def quotes(self, plan, **kwargs):
        self.calls.append(plan)
        from types import SimpleNamespace

        def fetch(symbol, day, interval, exchange, opening, closing, limit):
            # Empty closing auction in the full session.
            rows = [dict(symbol=symbol, start_ts=t, low=90, high=101, close=100, open=99, volume=20)
                    for t in range(opening, closing - 600, 60)]
            return dict(pages=1, state="ok", rows=rows, duplicates=0)

        yield SimpleNamespace(provider=plan["provider"], fetch=fetch)

    def tearDown(self):
        self.assertFalse(self.errors)

    def shot(self, name):
        if os.getenv("LAB_PREVIEW"):
            self.page.screenshot(path=str(Path(os.getenv("LAB_PREVIEW")) / name), full_page=True)

    def test_independent_window_collection_review_session_and_replay(self):
        p = self.page
        p.fill("#from", "2025-03-04")
        p.fill("#to", "2025-03-06")
        p.select_option("#dmMode", "cache")
        p.click("#feed")
        expect(p.locator("#dmPlanTiles")).to_contain_text("1,170")
        p.click("#dmAuthorize")
        p.click("#dmBack")
        self.assertFalse(self.calls)
        p.fill("#dmPages", "30")
        expect(p.locator("#dmAuthorize")).to_be_hidden()
        p.click("#feed")
        p.click("#dmAuthorize")
        expect(p.locator("#dmScope")).to_contain_text("005930")
        p.click("#dmStartJob")
        expect(p.locator("#dmCheckState")).to_contain_text("0 / 4")
        self.assertEqual(len(self.calls), 1)
        expect(p.locator("#dmNote")).to_contain_text("30행 누락")
        p.select_option("#dmSession", "continuous")
        p.click("#dmCheck")
        expect(p.locator("#dmCheckState")).to_contain_text("4 / 4")
        self.shot("dm-collection.png")
        p.locator(".dmUse").first.click()
        expect(p.locator("#train")).to_be_enabled()
        p.click("#train")
        p.click("#jobs button:text('결과')")
        p.wait_for_selector("#chart svg")
        p.click("#infer")
        expect(p.locator("#trace")).to_contain_text("actions")
        p.click('[data-pane="data"]')
        p.click("#dmLimits")
        p.click("#versions button")
        expect(p.locator("#versions")).to_contain_text("보호 해제")
        p.click("#dmCloseStorage")
        self.assertEqual(len(self.calls), 1)

    def test_change_two_contracts_without_changing_approved_project(self):
        p = self.page
        p.click('[data-kind="synthetic"]')
        p.fill("#dmDays", "4")
        p.click("#feed")
        expect(p.locator("#dmCheckState")).to_contain_text("4 / 4")
        grid = p.locator("#dmMatches")
        grid.locator("button:text('입력 편집')").first.click()
        p.select_option(".period", "1m")
        p.click("#dmApply")
        expect(p.locator("#dmCheckState")).to_contain_text("3 / 4")
        grid.locator("button:text('입력 편집')").first.click()
        p.click("#dmReset")
        p.fill(".length", "300")
        p.click("#dmApply")
        expect(p.locator("#dmEditError")).to_contain_text("512")
        p.fill(".length", "3")
        p.click("#dmAdd")
        p.check('#dmAccount input[value="equity"]')
        expect(p.locator("#dmWidth")).to_contain_text("시세 7개 + 계좌 3개")
        self.shot("dm-editor.png")
        p.click("#dmApply")
        expect(grid).to_contain_text("5분 × 3봉")
        grid.locator("button:text('입력 편집')").nth(1).click()
        p.fill(".length", "4")
        p.click("#dmApply")
        expect(grid).to_contain_text("5분 × 4봉")
        expect(grid).to_contain_text("5분 × 3봉")
        self.shot("dm-inputs.png")
        for w in [1024, 850, 390]:
            p.set_viewport_size({"width": w, "height": 900})
            self.assertTrue(p.evaluate("document.documentElement.scrollWidth <= innerWidth+1"), w)
        p.set_viewport_size({"width": 1280, "height": 860})
        grid.locator(".dmUse").nth(1).click()
        expect(p.locator("#inputs")).to_contain_text("5분 × 3봉")
        expect(p.locator("#train")).to_be_disabled()
        expect(p.locator("#dataset")).to_contain_text("시계열 입력 7개", timeout=30000)
        p.click("#review")
        p.click("#trust")
        expect(p.locator("#train")).to_be_enabled()
        p.click("#editStudy")
        p.click("#dmReset")
        p.click("#dmApply")
        expect(p.locator("#dataset")).to_contain_text("시계열 입력 4개")
        self.assertEqual(2, json.loads(p.input_value("#extra"))["inputs"]["inputs"][0]["length"])
        p.select_option("#project", "shared_q")
        self.assertNotIn("inputs", json.loads(p.input_value("#extra")))

    def test_csv_and_open_in_new_window(self):
        p = self.page
        (self.http.session.imports / "history.csv").write_text(
            "symbol,date,time,interval,open,high,low,close,volume\n" +
            "".join(f"005930,2025-03-04,09:{i:02d},1m,99,101,80,99,500\n" for i in range(50)),
            encoding="utf-8")
        p.click('[data-kind="csv"]')
        p.select_option("#dmFormat", "argos_csv")
        p.fill("#dmFile", "history.csv")
        p.click("#feed")
        expect(p.locator("#dmList")).to_contain_text("005930")
        with p.context.expect_page() as other:
            p.click("#dmOpen")
        child = other.value
        expect(child.locator("#dmList")).to_contain_text("ARGOS CSV")
        expect(child.locator("#dmEditor")).to_be_hidden()
        self.assertNotIn("#", child.url)
        child.close()
        self.assertFalse(self.calls)
        p.on("dialog", lambda dialog: dialog.accept())
        p.click("#dmList button:text('해제')")
        expect(p.locator("#dmEmpty")).to_be_visible()
