"""Public research browser tests with intercepted API responses and no model calls."""

import mimetypes
import os
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
import unittest


ROOT = Path(__file__).resolve().parents[1] / "web"
URL = "http://ayurip-ui.test"
ENGLISH = "What does the archived Patents Act say about traditional knowledge in section 3?"
HINDI = "संग्रहीत पेटेंट अधिनियम की धारा 3(p) में पारंपरिक ज्ञान के बारे में क्या कहा गया है?"
CAPABILITIES = {"demo": True, "answer_generation_enabled": True, "hosted_query_embeddings": True}
ARCHIVE_NOTICE = (
    "IP India archives only; not certified legal advice. Archived extracts only. Legal status is unknown; "
    "quotations do not establish current law or personal legal or medical advice."
)
HIT = {
    "title": "Synthetic archived provision",
    "text": '<img src=x onerror="window.fixtureInjection=true"> Synthetic text only.',
    "document_id": "test-document",
    "chunk_id": "test-passage",
    "source": "ipindia",
    "legal_domain": "Patent",
    "source_url": "https://ipindia.gov.in/synthetic.pdf",
    "page_start": 2,
    "page_end": 2,
    "section": "3",
    "status": "unknown",
    "raw_sha256": "0" * 64,
    "retrieved_at": "2026-11-14T00:00:00+00:00",
}


@unittest.skipUnless(os.environ.get("AYURIP_RUN_BROWSER_TESTS") == "1", "Opt-in installed-browser test")
class PublicUIBrowserTests(unittest.TestCase):
    def setUp(self):
        from playwright.sync_api import expect, sync_playwright

        self.expect = expect
        playwright = sync_playwright().start()
        self.addCleanup(playwright.stop)
        executable = os.environ.get("AYURIP_BROWSER_EXECUTABLE")
        if not executable and os.name == "nt":
            executable = "C:/Program Files/Google/Chrome/Application/chrome.exe"
        self.browser = playwright.chromium.launch(
            headless=True, **({"executable_path": executable} if executable else {})
        )
        self.addCleanup(self.browser.close)
        context = self.browser.new_context(viewport={"width": 1365, "height": 900}, reduced_motion="reduce")
        self.addCleanup(context.close)
        self.page = context.new_page()
        self.page.set_default_timeout(7000)
        self.page.clock.install()
        self.page.clock.pause_at(self.page.evaluate("Date.now()") + 1000)
        self.errors = []
        self.page.on("pageerror", lambda error: self.errors.append(str(error)))
        context.route("**/*", self.serve)
        self.requests = []
        self.pending = []
        self.payloads = []
        self.health = "ready"
        self.search = "hits"
        self.hold_capabilities = False
        self.capabilities = CAPABILITIES
        self.capability_responses = []
        self.answer = "answered"

    def serve(self, route):
        url = urlsplit(route.request.url)
        if url.hostname != "ayurip-ui.test":
            return route.abort()
        path = url.path
        self.requests.append(path)
        if path == "/health":
            if self.health == "timeout":
                return
            return route.fulfill(
                status=200 if self.health == "ready" else 503,
                json={"status": "ok" if self.health == "ready" else "unavailable",
                      "readiness": {"state": self.health}},
            )
        if path == "/capabilities":
            if self.hold_capabilities:
                self.pending.append(route)
                return
            override = self.capability_responses.pop(0) if self.capability_responses else self.capabilities
            if override is None:
                return route.fulfill(status=503, json={"reason": "temporarily_unavailable"})
            return route.fulfill(json=override)
        if path == "/sources":
            return route.fulfill(json={
                "index_available": True,
                "active_generation_id": "test-generation",
                "sources": [
                    {"source_id": "ipindia", "searchable_document_count": 2,
                     "last_successful_capture": "2026-10-01T00:00:00+00:00"},
                    {"source_id": "indiacode", "searchable_document_count": 0},
                    {"source_id": "tkdl", "searchable_document_count": 0},
                ],
            })
        if path == "/search":
            self.assertIn("q", parse_qs(url.query))
            if self.search == "warming":
                self.health = "initializing"
                return route.fulfill(status=503, json={"reason": "initializing"})
            if self.search == "limited":
                return route.fulfill(status=429, json={"reason": "rate_limit"})
            forged = {**HIT, "chunk_id": "forged", "source_url": "https://ipindia.gov.in.evil.test/forged.pdf"}
            return route.fulfill(json={"hits": [] if self.search == "empty" else [HIT, forged]})
        if path == "/answer":
            self.payloads.append(route.request.post_data_json)
            if self.answer == "expired":
                return route.fulfill(status=403, json={
                    "status": "unavailable", "reason": "answer_session_required", "claims": [],
                    "notice": f"Classroom research demo: {ARCHIVE_NOTICE}",
                })
            return route.fulfill(json={
                "status": "answered", "claims": [{"text": "Synthetic archival quotation.", "citations": [HIT]}],
                "provider": {"model": "synthetic-model"},
                "notice": f"Classroom research demo: {ARCHIVE_NOTICE}",
            })
        if path in {"/", "/research"}:
            file = ROOT / ("index.html" if path == "/" else "research.html")
            return route.fulfill(body=file.read_bytes(), content_type="text/html; charset=utf-8")
        if path.startswith("/assets/"):
            file = (ROOT / path.removeprefix("/assets/")).resolve()
            if file.is_relative_to(ROOT) and file.is_file():
                mime = "text/javascript" if file.suffix == ".js" else mimetypes.guess_type(file.name)[0]
                return route.fulfill(body=file.read_bytes(), content_type=mime or "application/octet-stream")
        return route.fulfill(status=404)

    def open_research(self):
        self.page.goto(URL + "/research")

    def advance(self, milliseconds):
        self.page.clock.run_for(milliseconds)

    def advance_capability_retry(self):
        with self.page.expect_response(lambda response: urlsplit(response.url).path == "/capabilities") as observed:
            self.advance(3000)
        observed.value.finished()
        self.page.evaluate("Promise.resolve()")

    def test_transient_health_timeout_and_deadline_preserve_form(self):
        page, expect = self.page, self.expect
        self.health = "timeout"
        self.open_research()
        page.locator("#question").fill("Draft research question")
        page.locator(".filter-accordion summary").click()
        page.locator("#source-filter").select_option("ipindia")
        page.locator("#domain-filter").select_option("Patent")
        self.advance(10000)
        expect(page.locator("#health-label")).to_have_text("Starting the archive…")
        expect(page.locator("#submit-button")).to_be_disabled()
        expect(page.locator("#retry-service")).to_be_hidden()
        self.assertNotIn("/capabilities", self.requests)
        self.health = "initializing"
        page.clock.fast_forward(80050)
        expect(page.locator("#health-label")).to_have_text("Service unavailable")
        expect(page.locator("#retry-service")).to_be_visible()
        probes = self.requests.count("/health")
        self.advance(12000)
        self.assertEqual(self.requests.count("/health"), probes)

        self.health = "failed"
        page.locator("#retry-service").click()
        expect(page.locator("#health-label")).to_have_text("Service unavailable")
        failed_probes = self.requests.count("/health")
        self.advance(5000)
        self.assertEqual(self.requests.count("/health"), failed_probes)
        self.health = "ready"
        page.locator("#retry-service").click()
        expect(page.locator("#submit-button")).to_be_enabled()
        expect(page.locator("#demo-examples")).to_be_visible()
        expect(page.locator("#question")).to_have_value("Draft research question")
        expect(page.locator("#source-filter")).to_have_value("ipindia")
        expect(page.locator("#domain-filter")).to_have_value("Patent")
        self.assertEqual(self.errors, [])

    def test_capability_requests_are_serialized_and_stale_replies_are_ignored(self):
        page, expect = self.page, self.expect
        self.hold_capabilities = True
        self.open_research()
        expect(page.locator("#submit-button")).to_be_enabled()
        page.locator("#question").fill("Archived provision for search")
        self.search = "warming"
        page.locator("#submit-button").click()
        expect(page.locator("#health-label")).to_have_text("Starting the archive…")
        expect(page.locator("#submit-button")).to_be_disabled()
        self.assertEqual(self.requests.count("/capabilities"), 1)
        self.health = "ready"
        self.advance(3000)
        expect(page.locator("#submit-button")).to_be_enabled()
        self.assertEqual(self.requests.count("/capabilities"), 1)
        self.assertEqual(len(self.pending), 1)
        self.hold_capabilities = False
        self.capability_responses = [{**CAPABILITIES, "answer_generation_enabled": False}, None]
        self.pending.pop().fulfill(json=CAPABILITIES)
        expect(page.locator("#demo-status")).to_have_text("Checking AI availability…")
        expect(page.locator("#demo-examples")).to_be_hidden()
        self.assertEqual(self.requests.count("/capabilities"), 2)
        self.advance_capability_retry()
        self.assertEqual(self.requests.count("/capabilities"), 3)
        expect(page.locator("#demo-examples")).to_be_hidden()
        self.advance_capability_retry()
        expect(page.locator("#demo-examples")).to_be_visible()
        self.assertEqual(self.requests.count("/capabilities"), 4)
        expect(page.locator("#question")).to_have_value("Archived provision for search")
        self.assertEqual(self.errors, [])

    def test_demo_examples_require_consent_and_expired_sessions_recover(self):
        page, expect = self.page, self.expect
        self.open_research()
        expect(page.locator("#demo-examples")).to_be_visible()
        for index, width, question in ((0, 1365, ENGLISH), (1, 390, HINDI)):
            with self.subTest(width=width):
                page.set_viewport_size({"width": width, "height": 844})
                page.locator("#research-mode").select_option("answer")
                page.locator("#demo-consent").check()
                requested = len(self.requests)
                page.locator("[data-demo-query]").nth(index).click()
                expect(page.locator("#question")).to_have_value(question)
                expect(page.locator("#question")).to_be_focused()
                expect(page.locator("#research-mode")).to_have_value("answer")
                expect(page.locator("#demo-consent")).not_to_be_checked()
                page.locator("#submit-button").click()
                self.assertEqual(len(self.requests), requested)
                page.locator("#demo-consent").check()
                page.locator("#submit-button").click()
                expect(page.locator(".evidence-quote")).to_have_text("Synthetic archival quotation.")
                expect(page.locator(".result-notice")).to_have_text(f"Reminder: {ARCHIVE_NOTICE}")
                self.assertEqual(self.payloads[-1]["question"], question)
                self.assertTrue(self.payloads[-1]["acknowledged_nonconfidential"])
                self.assertTrue(self.payloads[-1]["acknowledged_external_processing"])
                self.assertLessEqual(page.evaluate("document.documentElement.scrollWidth"), width)
                expect(page.locator("#results a").first).to_have_attribute(
                    "href", "https://ipindia.gov.in/synthetic.pdf#page=2"
                )
        self.answer = "expired"
        page.locator("#submit-button").click()
        expect(page.get_by_text("The AI browser session expired.", exact=False)).to_be_visible()
        expect(page.locator(".result-notice")).to_have_text(f"Reminder: {ARCHIVE_NOTICE}")
        expect(page.locator("#submit-button")).to_be_enabled()
        self.assertEqual(self.requests.count("/capabilities"), 2)
        self.assertEqual(self.requests.count("/answer"), 3)
        expect(page.locator("#question")).to_have_value(HINDI)

        self.capabilities = {**CAPABILITIES, "answer_generation_enabled": False}
        with page.expect_response(lambda response: urlsplit(response.url).path == "/capabilities") as observed:
            page.locator("#submit-button").click()
        observed.value.finished()
        page.evaluate("Promise.resolve()")
        expect(page.locator("#demo-status")).to_have_text("Checking AI availability…")
        self.advance_capability_retry()
        self.advance_capability_retry()
        expect(page.locator("#demo-status")).to_have_text("AI extracts are temporarily unavailable.")
        expect(page.locator("#submit-button")).to_be_disabled()
        expect(page.locator("#research-mode")).to_have_value("answer")
        expect(page.locator("#question")).to_have_value(HINDI)
        self.assertEqual(self.requests.count("/answer"), 4)
        page.locator("#use-evidence-search").click()
        expect(page.locator("#research-mode")).to_have_value("search")
        expect(page.locator("#submit-button")).to_be_enabled()
        self.assertNotIn("/search", self.requests)
        self.assertEqual(self.errors, [])

    def test_research_only_citations_source_panel_and_search_states(self):
        page, expect = self.page, self.expect
        self.capabilities = {"answer_generation_enabled": False, "answer_generation_reason": "three_source_not_certified"}
        self.open_research()
        expect(page.locator("#submit-button")).to_be_enabled()
        expect(page.locator("#demo-controls")).to_be_hidden()
        expect(page.locator("#service-notice")).to_be_hidden()
        expect(page.locator(".form-foot p")).to_have_count(0)
        expect(page.locator("#coverage-note")).to_contain_text("2 archived documents.")
        page.locator("#question").fill("Synthetic research question")
        page.locator("#submit-button").click()
        expect(page.locator(".evidence-card")).to_have_count(2)
        expect(page.locator("#results-title")).to_be_focused()
        self.assertEqual(page.locator("#results img").count(), 0)
        self.assertFalse(page.evaluate("Boolean(window.fixtureInjection)"))
        self.assertIn(HIT["text"], page.locator(".evidence-quote").first.inner_text())
        expect(page.locator(".evidence-card").first.locator("h3 a")).to_have_attribute(
            "href", "https://ipindia.gov.in/synthetic.pdf#page=2"
        )
        self.assertEqual(page.locator(".evidence-card").nth(1).locator("a").count(), 0)
        page.locator(".toggle-quote").first.click()
        expect(page.locator(".toggle-quote").first).to_have_attribute("aria-expanded", "true")
        page.locator(".provenance-box summary").first.click()
        self.assertIn("0" * 64, page.locator(".provenance-box").first.inner_text())
        page.locator("#source-detail-button").click()
        expect(page.locator("#source-panel")).to_be_visible()
        expect(page.locator("#source-list .source-row")).to_have_count(1)
        expect(page.locator("#source-details h3")).to_have_text("IP India")
        expect(page.locator(".mobile-source-links a")).to_have_count(1)
        expect(page.locator(".mobile-source-links a")).to_have_attribute("href", "https://ipindia.gov.in")
        self.assertIn("Oct 2026", page.locator("#source-details").inner_text())
        page.locator("#source-panel-title").press("Escape")
        expect(page.locator("#source-detail-button")).to_be_focused()
        page.locator("#edit-search").click()
        expect(page.locator("#question")).to_be_focused()
        self.search = "limited"
        page.locator("#submit-button").click()
        expect(page.get_by_text("Please pause before trying again.", exact=True)).to_be_visible()
        self.search = "empty"
        page.locator("#submit-button").click()
        expect(page.get_by_text("Try a different research phrase.", exact=True)).to_be_visible()
        expect(page.locator("#question")).to_have_value("Synthetic research question")
        self.assertNotIn("/answer", self.requests)
        self.assertNotIn("/api/passport", self.requests)
        self.assertEqual(self.errors, [])


if __name__ == "__main__":
    unittest.main()
