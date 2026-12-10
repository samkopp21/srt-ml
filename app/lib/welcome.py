"""Welcome tab (landing page, 10/12/2026): a short video introduction (2 min 20), then the guided case study.

Unlike the analysis tabs (dense terminal layout, docs/dashboard_style.md), this page is a readable landing
page: one centred column of at most 1,100 px, larger text and more vertical space (CSS block "Welcome" of
lib/theme.py, scoped to the container key "welcome"). Colours and fonts are those of the theme, in dark
and light mode.

The video is a plain HTML video element (st.video cannot show a poster image): browser controls, no
autoplay, preload="none" (nothing is downloaded before the click), poster = still image that already
carries a play button; a click on it plays the video with sound (CLICK_TO_PLAY_JS: Chrome and Edge do
not do it natively). Both files are served by Streamlit's static file serving (server.enableStaticServing
in .streamlit/config.toml): app/static/<name> is served at the RELATIVE URL app/static/<name>, which
resolves locally (http://localhost:8501/app/static/<name>) and on Streamlit Community Cloud (app served
under /~/+/). deploy/ holds data only: nothing to copy there.

"Back to case study" on a tab opened by a "Show me" button brings the visitor back to the case study,
under the video (lib/case_study.RETURN: one-off scroll to the anchor CASE_ANCHOR).
"""

from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

from lib import case_study
from lib import components as UI

STATIC = Path(__file__).resolve().parents[1] / "static"   # app/static (next to main.py)
URL_PREFIX = "app/static/"                                 # relative URL of that folder, locally and online
VIDEO = "intro.mp4"                                        # copy of docs/video/intro_srt_ml_v3c_voice.mp4
POSTER = "intro_poster.jpg"                                # copy of docs/video/intro_poster.jpg
VIDEO_LENGTH = "2 min 20 s"
INVITE_PARTS = ("Start here:", "a short introduction to the project", "(2 min 20, sound on)")
INVITE = " ".join(INVITE_PARTS)
CASE_HEADING = "Now it's your turn: two banks, one deal"
CASE_ANCHOR = "case-study"
CONTROL_BAR_PX = 56          # bottom band of the player left to the browser's own controls (volume, seek...)
# Click on the image = play with sound. Firefox does it natively, Chrome and Edge do not (checked 10/12/2026 in
# Edge, headless and in a window: a click on the poster did nothing). The script toggles play / pause only when
# the browser itself did not react to the click (state unchanged right after it), so it never fights a native
# toggle; clicks in the control bar are left alone. play() follows the click: sound allowed, no autoplay.
CLICK_TO_PLAY_JS = """
(function () {
  function wire(tries) {
    const videos = document.querySelectorAll('.srt-welcome-video video');
    if (!videos.length) { if (tries < 40) setTimeout(function () { wire(tries + 1); }, 125); return; }
    videos.forEach(function (v) {
      if (v.dataset.srtClick) return;
      v.dataset.srtClick = '1';
      v.addEventListener('click', function (e) {
        if (e.clientY > v.getBoundingClientRect().bottom - %d) return;
        const was = v.paused;
        setTimeout(function () {
          if (v.paused !== was) return;
          if (was) { const p = v.play(); if (p) p.catch(function () {}); } else { v.pause(); }
        }, 0);
      });
    });
  }
  wire(0);
})();
""" % CONTROL_BAR_PX


def static_url(name: str) -> str:
    return URL_PREFIX + name


def video_html() -> str:
    """Invitation line and video player (poster first, plays with sound on click)."""
    video, poster = html.escape(static_url(VIDEO)), html.escape(static_url(POSTER))
    head, text, sound = (html.escape(x) for x in INVITE_PARTS)
    return (
        "<div class='srt-welcome-intro'>"
        f"<div class='srt-welcome-invite'><b>{head}</b> {text} <span>{sound}</span></div>"
        "<div class='srt-welcome-video'>"
        f"<video controls preload='none' playsinline poster='{poster}' "
        f"aria-label='Introduction to the project, {VIDEO_LENGTH}, narrated'>"
        f"<source src='{video}' type='video/mp4'>"
        f"Your browser cannot play this video: <a href='{video}'>download it (MP4)</a>.</video>"
        f"</div></div><script>{CLICK_TO_PLAY_JS}</script>")


def case_heading_html() -> str:
    """Title of the case-study part, with the anchor used by "Back to case study"."""
    return (f"<div id='{CASE_ANCHOR}' class='srt-welcome-case'>"
            "<div class='srt-welcome-kicker'>Guided case study · about five minutes</div>"
            f"<div class='srt-welcome-h'>{html.escape(CASE_HEADING)}</div>"
            "<div class='srt-welcome-lead'>Six steps. Each “Show me” button opens another tab with every setting "
            "already filled in; the strip at the top of that tab brings you back here.</div></div>")


def _scroll_to_case() -> None:
    """Back from a step: scroll down to the case study (once; the page otherwise opens on the video)."""
    st.html("<script>(function () {"
            f"const go = () => {{ const el = document.getElementById('{CASE_ANCHOR}'); "
            "if (el) el.scrollIntoView({block: 'start'}); };"
            "go(); setTimeout(go, 250); setTimeout(go, 900); })();</script>",
            unsafe_allow_javascript=True)


def render() -> None:
    with st.container(key="welcome"):
        if (STATIC / VIDEO).exists() and (STATIC / POSTER).exists():
            st.html(video_html(), unsafe_allow_javascript=True)      # our own script only (CLICK_TO_PLAY_JS)
        else:
            UI.note("The introduction video is not part of this copy of the app (app/static/intro.mp4). "
                    "The guided case study below works as usual.", "warn")
        st.html(case_heading_html())
        if st.session_state.pop(case_study.RETURN, False):
            _scroll_to_case()
        with UI.about():
            UI.about_section("Introduction video")
            st.caption(f"{VIDEO_LENGTH}, narrated in English: the question, the data, the model and the SRT pricer. "
                       "It never starts on its own: click the image to play it with sound.")
        case_study.render()
