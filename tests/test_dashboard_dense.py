"""Dense dashboard (10/12/2026): fixed page layout, ghost-tile fix, About this view, no page titles."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
sys.path.insert(0, str(APP))

from lib import components, data, pricer_page  # noqa: E402

GHOST = "Next four quarters · production"          # Bank explorer tile that stayed under other tabs
TABS = ["app_pages/1_Overview.py", "app_pages/2_Bank_explorer.py", "app_pages/3_Model_performance.py",
        "app_pages/4_Features.py", "app_pages/5_SRT_pricer.py", "app_pages/6_Data_and_method.py"]


def _app():
    from streamlit.testing.v1 import AppTest
    if data.missing_files():
        pytest.skip("data/dashboard absent : lancer scripts/build_dashboard_data.py")
    at = AppTest.from_file(str(APP / "main.py"), default_timeout=120)
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    return at


def _html(node) -> str:
    return " ".join(str(h.proto) for h in node.get("html"))


def test_tab_change_empties_the_page_slot(monkeypatch):
    """The ghost-tile fix: on a tab change the page is drawn in a fresh slot (st.empty first, so the
    previous tab's elements are dropped at once); a rerun of the same tab keeps the usual container."""
    calls = []
    real = components._fresh_slot
    monkeypatch.setattr(components, "_fresh_slot", lambda: calls.append(1) or real())
    at = _app()
    assert len(calls) == 1                                     # first tab shown
    at.run()
    assert len(calls) == 1                                     # same tab again: no emptying
    at.switch_page("app_pages/2_Bank_explorer.py").run()
    assert len(calls) == 2
    # a widget change on the same tab (enabled online too: "Latest-report banks only" is not)
    at.selectbox(key="explorer_shap_target").set_value("re").run()
    assert len(calls) == 2
    for n, page in enumerate(["app_pages/4_Features.py", "app_pages/5_SRT_pricer.py"], start=3):
        at.switch_page(page).run()
        assert not at.exception, [e.message for e in at.exception]
        assert len(calls) == n


def test_every_tab_has_the_same_top_level_layout_and_no_ghost():
    """Header strip, notices and ONE page slot on every tab: nothing of a tab is drawn after the slot,
    so a longer previous tab cannot leave elements at the bottom. The production tile exists only on
    the Bank explorer."""
    at = _app()
    shapes = set()
    for page in ["app_pages/2_Bank_explorer.py", *TABS]:
        at.switch_page(page).run()
        assert not at.exception, [e.message for e in at.exception]
        children = list(at.main.children.values())
        shapes.add(len(children))
        slot = children[-1]
        assert (GHOST in _html(at)) == page.endswith("2_Bank_explorer.py"), page
        if GHOST in _html(at):
            assert GHOST in _html(slot)                        # inside the page slot
    assert len(shapes) == 1, shapes


def test_no_page_title_and_every_tab_has_its_help_bubble():
    at = _app()
    for page in TABS:
        at.switch_page(page).run()
        text = _html(at)
        assert "srt-page-head" not in text                     # big title + lead sentence removed
        assert "srt-help" in text and "data-tip" in text       # (?) next to the tab name in the strip
    assert set(components.PAGE_HELP) >= {"Welcome", "Overview", "Bank explorer", "Model performance",
                                         "Features", "SRT pricer", "Data and method"}


def test_about_this_view_holds_the_notes():
    """Method notes leave the page body: they are in the About this view menu (inline when a page is
    rendered without the header strip, as here after pricing)."""
    at = _app()
    at.switch_page("app_pages/4_Features.py").run()
    captions = " ".join(c.value for c in at.caption)
    assert "not causal effects" in captions                    # Features disclaimer, now in About
    at.switch_page("app_pages/5_SRT_pricer.py").run()
    at.radio(key="loss_source").set_value("Manual losses").run()
    assert not any("Fair coupon." in m.value for m in at.markdown)
    at.button(key="price_deal").click().run()
    assert not at.exception, [e.message for e in at.exception]
    assert any(pricer_page.HOW_TO_READ.strip()[:40] in m.value for m in at.markdown)


def test_guardrails_are_one_short_line_with_details_collapsed():
    at = _app()
    at.switch_page("app_pages/5_SRT_pricer.py").run()
    at.radio(key="loss_source").set_value("Manual losses").run()
    at.number_input(key="pool_amount").set_value(50.0).run()   # small pool -> guardrail
    at.button(key="price_deal").click().run()
    assert not at.exception, [e.message for e in at.exception]
    result = at.session_state["priced_result"]
    assert "small_pool" in result.warning_codes
    assert "Guardrails (" in _html(at) and "small pool" in _html(at)
    assert any(e.label.startswith("Guardrail details") for e in at.expander)


def test_guard_labels_cover_every_code():
    for code in pricer_page.GUARD_SHORT:
        assert pricer_page.guard_label(code) == pricer_page.GUARD_SHORT[code]
    assert pricer_page.guard_label("family_out_of_domain_ci").startswith("C&I") or \
        "outside domain" in pricer_page.guard_label("family_out_of_domain_ci")
    assert pricer_page.guard_label("something_new") == "something new"
