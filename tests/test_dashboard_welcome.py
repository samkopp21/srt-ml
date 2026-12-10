"""Page Welcome (10/12/2026) : onglet d'accueil = video d'introduction + cas pratique guide (brique 8e).

- ordre des onglets (Welcome, Overview, SRT pricer, Bank explorer, Model performance, Features, Data and
  method), Welcome seule page par defaut, url_path inchanges pour les autres pages (lecture de app/main.py) ;
- la page d'accueil contient le lecteur video (balise video avec image d'accueil, commandes, sans lecture
  automatique, servi depuis app/static par une URL relative), puis le cas pratique ; sombre et clair ;
- app/static/intro.mp4 et intro_poster.jpg existent (copies de docs/video), le service des fichiers
  statiques est active (.streamlit/config.toml), les videos de travail de docs/video sont ignorees par Git ;
- chaque bouton « Show me » / « Try it » ouvre la bonne page (bandeau « Case study · step N of 6 ») et
  « Back to case study » revient sur Welcome, au niveau du cas pratique (defilement une seule fois) ;
- sans la video, un message remplace le lecteur et le cas pratique reste.
Le controle dans un vrai navigateur (image d'accueil, clic = lecture avec le son, debordements, captures)
est decrit dans docs/dashboard_welcome.md.
"""

from __future__ import annotations

import ast
import html
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
sys.path.insert(0, str(APP))

from lib import case_study as CS  # noqa: E402
from lib import components, data, welcome  # noqa: E402

TABS = [("Welcome", "welcome"), ("Overview", "overview"), ("SRT pricer", "srt_pricer"),
        ("Bank explorer", "bank_explorer"), ("Model performance", "model_performance"), ("Features", "features"),
        ("Data and method", "data_method")]


def _main_pages() -> list[dict]:
    """The PAGES list of app/main.py, in order: file, title, url_path, default."""
    tree = ast.parse((APP / "main.py").read_text(encoding="utf-8"))
    pages_list = next(n.value for n in tree.body if isinstance(n, ast.Assign)
                      and any(getattr(t, "id", None) == "PAGES" for t in n.targets))
    pages = []
    for call in pages_list.elts:
        kw = {k.arg: ast.literal_eval(k.value) for k in call.keywords if k.arg in ("title", "url_path", "default")}
        pages.append({"file": ast.literal_eval(call.args[0]), "default": kw.get("default", False), **kw})
    return pages


def _app(light: bool = False):
    from streamlit.testing.v1 import AppTest
    if data.missing_files():
        pytest.skip("data/dashboard absent : lancer scripts/build_dashboard_data.py")
    at = AppTest.from_file(str(APP / "main.py"), default_timeout=180)
    at.session_state["light_mode"] = light
    at.run()
    _clean(at)
    return at


def _clean(at):
    assert not at.exception, [e.message for e in at.exception]


def _html(at) -> str:
    """Raw HTML of every st.html block of the run (as sent to the browser)."""
    return " ".join(h.proto.body for h in at.get("html"))


# --------------------------------------------------------------------------------------------
# Navigation (no data needed)
# --------------------------------------------------------------------------------------------
def test_tab_order_and_welcome_is_the_only_default_page():
    pages = _main_pages()
    assert [(p["title"], p["url_path"]) for p in pages] == TABS
    assert [p["title"] for p in pages if p["default"]] == ["Welcome"]       # the site's link opens Welcome
    assert pages[0]["file"] == "app_pages/0_Welcome.py"
    for p in pages:
        assert (APP / p["file"]).is_file(), p["file"]
    assert not (APP / "app_pages" / "0_Case_study.py").exists()
    assert set(components.PAGE_HELP) == {t for t, _ in TABS}                # (?) bubble of every tab


def test_case_study_targets_are_pages_of_the_navigation():
    """The pages opened by the buttons (st.switch_page) and their titles (banner) match app/main.py."""
    by_file = {p["file"]: p["title"] for p in _main_pages()}
    for key, (file, title) in CS.PAGES.items():
        assert by_file.get(file) == title, key
    assert CS.PAGES["case"] == ("app_pages/0_Welcome.py", "Welcome")


def test_static_files_and_static_serving():
    video, poster = welcome.STATIC / welcome.VIDEO, welcome.STATIC / welcome.POSTER
    assert video.is_file() and poster.is_file()
    assert welcome.STATIC == APP / "static"                                 # next to main.py: Streamlit's rule
    assert 1 * 1024 ** 2 < video.stat().st_size < 50 * 1024 ** 2            # GitHub warns above 50 MB
    assert video.read_bytes()[4:8] == b"ftyp" and poster.read_bytes()[:3] == b"\xff\xd8\xff"   # MP4, JPEG
    assert poster.read_bytes() == (ROOT / "docs" / "video" / "intro_poster.jpg").read_bytes()
    source = ROOT / "docs" / "video" / "intro_srt_ml_v3c_voice.mp4"         # ignored by Git: absent from a clone
    if source.exists():
        assert source.stat().st_size == video.stat().st_size and source.read_bytes() == video.read_bytes()
    config = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert config["server"]["enableStaticServing"] is True
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "docs/video/*.mp4" in ignore
    assert not any(line.strip().startswith(("app", "/app", "*.mp4", "*.jpg")) for line in ignore)


def test_video_html_has_a_poster_and_no_autoplay():
    h = welcome.video_html()
    assert "<video controls preload='none' playsinline poster='app/static/intro_poster.jpg'" in h
    assert "<source src='app/static/intro.mp4' type='video/mp4'>" in h
    assert "autoplay" not in h and "muted" not in h                          # sound on, starts on click only
    assert "Start here:" in h and "a short introduction to the project" in h
    assert "(2 min 20, sound on)" in h and "2-minute" not in h          # the video lasts 2 min 20 s
    assert "play()" in h and "getBoundingClientRect().bottom - 56" in h      # click on the image = play


# --------------------------------------------------------------------------------------------
# The page itself
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("light", [False, True])
def test_landing_page_is_welcome_with_the_video_then_the_case_study(light):
    at = _app(light)
    text = _html(at)
    assert "<div class='srt-crumb'>Welcome" in text                          # tab name in the header strip
    video = [h for h in at.get("html") if "<video" in h.proto.body]
    assert len(video) == 1
    body = video[0].proto.body
    assert "poster='app/static/intro_poster.jpg'" in body and "src='app/static/intro.mp4'" in body
    assert "controls" in body and "preload='none'" in body and "autoplay" not in body
    assert video[0].proto.unsafe_allow_javascript                            # the click-to-play script runs
    # order: invitation and video first, then the case study with its six steps and its conclusion
    for later in (welcome.CASE_HEADING, "Which deal would you do?", "Step 1 · ", "Step 6 · ", CS.CONCLUSION):
        assert text.index("<video") < text.index(html.escape(later)), later
    assert "id='case-study'" in text
    assert "scrollIntoView" not in text                                      # a plain visit opens on the video
    assert "Go further (optional)" in [e.label for e in at.expander]
    assert at.session_state[CS.STATE] is None


BUTTONS = [("case_show_1", "Overview", 1), ("case_show_2a", "Bank explorer", 2), ("case_show_2b", "Bank explorer", 2),
           ("case_show_3a", "SRT pricer", 3), ("case_show_3b", "SRT pricer", 3), ("case_show_4a", "SRT pricer", 4),
           ("case_show_4b", "SRT pricer", 4), ("case_show_5", "SRT pricer", 5), ("case_show_6", "Model performance", 6),
           ("case_try_student", "SRT pricer", 6), ("case_try_yield", "SRT pricer", 6),
           ("case_try_quality", "SRT pricer", 6)]


@pytest.mark.parametrize("key, title, step", BUTTONS)
def test_every_show_me_button_opens_the_right_page(key, title, step):
    at = _app()
    at.button(key=key).click().run()
    _clean(at)
    state = at.session_state[CS.STATE]
    assert state["page"] == title and state["step"] == step
    # the banner is drawn only when the tab really shown is the one of the step (main.py: page.title)
    assert [b.key for b in at.button if b.key == "case_study_back"] == ["case_study_back"]
    assert "<video" not in _html(at)


def test_back_to_case_study_returns_to_welcome_at_the_case_study():
    at = _app()
    at.button(key="case_show_3a").click().run()
    _clean(at)
    at.button(key="case_study_back").click().run()
    _clean(at)
    text = _html(at)
    assert "<video" in text and "Which deal would you do?" in text           # Welcome again
    scroll = [h for h in at.get("html") if "scrollIntoView" in h.proto.body]
    assert len(scroll) == 1 and scroll[0].proto.unsafe_allow_javascript
    assert f"getElementById('{welcome.CASE_ANCHOR}')" in scroll[0].proto.body
    assert CS.RETURN not in at.session_state
    at.run()                                                                 # once only
    assert "scrollIntoView" not in _html(at)


def test_missing_video_gives_a_note_and_keeps_the_case_study(tmp_path, monkeypatch):
    monkeypatch.setattr(welcome, "STATIC", tmp_path)
    at = _app()
    text = _html(at)
    assert "<video" not in text and "introduction video is not part of this copy" in text
    assert "Which deal would you do?" in text and "case_show_1" in {b.key for b in at.button}


def test_welcome_css_is_scoped_and_not_dense():
    from lib import theme
    css = theme._CSS % {"vars": "", "sans": "", "mono": ""}
    assert ".st-key-welcome { max-width: 1100px" in css
    assert "aspect-ratio: 16 / 9" in css and "border-radius: 6px" in css
    rules = [r for r in css.split("}") if "welcome" in r or "srt-wstep" in r]
    assert rules and all("{" in r for r in rules)
    # every Welcome-only rule is scoped: the dense tabs are not touched
    for r in rules:
        selectors = r.split("{")[0].split("*/")[-1]
        for sel in selectors.split(","):
            sel = sel.strip()
            if sel:
                assert "welcome" in sel or sel.startswith(".srt-wstep"), sel
