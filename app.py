"""
SaaSquatch – AI News Intelligence
Single-file Streamlit application for enriched company news + social media signals.
Sources: Newsdata.io / NewsAPI.org + Reddit + Gemini LLM social analysis.
Run with:  streamlit run app.py
"""

from __future__ import annotations

import html as _html
import json as _json
import os
from datetime import date as _date, datetime as _dt, timedelta as _timedelta
from pathlib import Path as _Path
from typing import Any

import requests as _requests
import streamlit as st
from dotenv import load_dotenv
from textblob import TextBlob

# ── Load .env (Google API key & HF token live here) ──────────────────────
load_dotenv(_Path(__file__).parent / ".env")
GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")
HF_TOKEN: str = os.getenv("HF_TOKEN", "")

# ── API endpoints ───────────────────────────────────────────────────────
NEWSDATA_API_BASE = "https://newsdata.io/api/1/latest"
NEWSDATA_ARCHIVE_BASE = "https://newsdata.io/api/1/archive"
NEWSAPI_API_BASE = "https://newsapi.org/v2/everything"

# ── Persistent sidebar-key storage ──────────────────────────────────────
_KEYS_FILE = _Path(__file__).parent / ".streamlit" / "keys.json"
_KEY_FIELDS = ("newsdata_key", "newsapi_key", "news_source")


def _load_saved_keys() -> dict[str, str]:
    try:
        return _json.loads(_KEYS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_keys(data: dict[str, str]) -> None:
    _KEYS_FILE.parent.mkdir(parents=True, exist_ok=True)
    _KEYS_FILE.write_text(_json.dumps(data, indent=2), encoding="utf-8")


# ══════════════════════════════════════════════════════════════════════════════
#  CURATED CHANNELS – only the best-of-the-best sources
# ══════════════════════════════════════════════════════════════════════════════

# ── Reddit: curated subreddits per vertical ──────────────────────────────────
REDDIT_CHANNELS: dict[str, list[str]] = {
    "Tech": [
        "technology", "programming", "MachineLearning", "artificial",
        "compsci", "netsec", "devops", "cscareerquestions",
    ],
    "Entrepreneurship": [
        "Entrepreneur", "startups", "SideProject", "smallbusiness",
        "indiehackers", "growmybusiness",
    ],
    "Business & Finance": [
        "business", "finance", "stocks", "investing",
        "wallstreetbets", "Economics", "PersonalFinance",
    ],
}

# ── X / Social: certified accounts & publications per vertical ───────────────
SOCIAL_CHANNELS: dict[str, dict[str, list[str]]] = {
    "Tech": {
        "X / Twitter": [
            "@TechCrunch", "@TheVerge", "@WIRED", "@ArsTechnica",
            "@MIT_CSAIL", "@GoogleAI", "@OpenAI", "@AndrewYNg",
            "@ylecun", "@kaborea",
        ],
        "LinkedIn": [
            "Satya Nadella", "Sundar Pichai", "Jensen Huang",
            "Sam Altman", "Fei-Fei Li",
        ],
        "HackerNews": ["top stories", "Show HN", "Ask HN"],
    },
    "Entrepreneurship": {
        "X / Twitter": [
            "@paulg", "@ycombinator", "@naval", "@elikidon",
            "@Jason", "@garrytan", "@saborea", "@dhh",
            "@pataborea", "@levelsio",
        ],
        "LinkedIn": [
            "Reid Hoffman", "Marc Andreessen", "Peter Thiel",
            "Paul Graham (essays)",
        ],
        "HackerNews": ["top stories", "Show HN", "Launch HN"],
    },
    "Business & Finance": {
        "X / Twitter": [
            "@WSJ", "@Forbes", "@Bloomberg", "@FT",
            "@CNBC", "@ReutersBiz", "@TheEconomist",
            "@elonmusk (business)", "@WarrenBuffett",
        ],
        "LinkedIn": [
            "Jamie Dimon", "Ray Dalio", "Larry Fink",
            "Mary Barra", "Tim Cook",
        ],
        "HackerNews": ["top stories"],
    },
}

# All vertical names for the sidebar multiselect
CHANNEL_VERTICALS: list[str] = list(REDDIT_CHANNELS.keys())


def _fetch_reddit(
    query: str,
    verticals: list[str] | None = None,
    limit_per_sub: int = 3,
) -> list[dict]:
    """Search ONLY curated subreddits. Returns normalised article dicts."""
    if verticals is None:
        verticals = list(REDDIT_CHANNELS.keys())

    # Collect the subreddits from selected verticals
    subs: list[str] = []
    for v in verticals:
        subs.extend(REDDIT_CHANNELS.get(v, []))
    # De-duplicate while preserving order
    seen: set[str] = set()
    unique_subs: list[str] = []
    for s in subs:
        if s.lower() not in seen:
            seen.add(s.lower())
            unique_subs.append(s)

    headers = {"User-Agent": "SaaSquatch/1.0 (news-intelligence)"}
    results: list[dict] = []

    for sub in unique_subs:
        try:
            url = f"https://www.reddit.com/r/{sub}/search.json"
            resp = _requests.get(
                url,
                params={
                    "q": query, "restrict_sr": "on",
                    "sort": "new", "limit": limit_per_sub, "t": "week",
                },
                headers=headers,
                timeout=10,
            )
            if resp.status_code == 429:  # rate-limited
                continue
            resp.raise_for_status()
            posts = resp.json().get("data", {}).get("children", [])
        except Exception:
            continue

        for child in posts:
            p = child.get("data", {})
            title = p.get("title", "")
            selftext = (p.get("selftext") or "")[:300]
            subreddit = p.get("subreddit_name_prefixed", f"r/{sub}")
            permalink = f"https://www.reddit.com{p.get('permalink', '')}"
            created = p.get("created_utc", 0)
            try:
                date_str = _dt.utcfromtimestamp(created).strftime("%b %d, %Y")
            except Exception:
                date_str = "\u2014"
            score = p.get("score", 0)
            num_comments = p.get("num_comments", 0)
            snippet = selftext if selftext else f"\u2b06 {score} upvotes \u00b7 \U0001f4ac {num_comments} comments"
            results.append({
                "title": title,
                "url": permalink,
                "source": f"Reddit \u00b7 {subreddit}",
                "date": date_str,
                "snippet": snippet,
                "source_type": "reddit",
            })
    return results


def _gemini_social_digest(
    query: str,
    verticals: list[str] | None = None,
) -> list[dict]:
    """Use Google Gemini to generate a social-media intelligence digest,
    constrained to ONLY certified/verified channels and accounts."""
    if not GOOGLE_API_KEY:
        return []
    if verticals is None:
        verticals = list(SOCIAL_CHANNELS.keys())

    # Build the trusted-sources section of the prompt from curated data
    source_lines: list[str] = []
    for v in verticals:
        ch = SOCIAL_CHANNELS.get(v, {})
        for platform, accounts in ch.items():
            acc_str = ", ".join(accounts)
            source_lines.append(f"  \u2022 {platform} ({v}): {acc_str}")
    trusted_block = "\n".join(source_lines)

    try:
        import google.generativeai as genai
        genai.configure(api_key=GOOGLE_API_KEY)
        model = genai.GenerativeModel("gemini-2.0-flash")
        prompt = (
            f"You are a business intelligence analyst.\n\n"
            f"Search your training knowledge for the LATEST social media posts, "
            f"threads, or news about: **{query}**\n\n"
            f"\u26a0\ufe0f CRITICAL CONSTRAINT \u2014 you MUST ONLY reference content from these "
            f"VERIFIED, CERTIFIED channels and accounts. Do NOT use any other source.\n\n"
            f"TRUSTED SOURCES:\n{trusted_block}\n\n"
            f"For each item, ALWAYS cite the specific account or publication it came from.\n\n"
            f"Return a JSON array of 3-5 objects with these exact keys:\n"
            f'  "title" \u2013 a concise headline (max 15 words)\n'
            f'  "source" \u2013 the specific account/channel (e.g. "@TechCrunch on X", '
            f'"Satya Nadella on LinkedIn", "HackerNews top story")\n'
            f'  "snippet" \u2013 2-3 sentence summary of the discussion/post\n'
            f'  "sentiment" \u2013 one of "positive", "negative", "neutral"\n\n'
            f"If you cannot find relevant content from THESE specific sources, "
            f"return an empty JSON array []. Do NOT fabricate or use unverified sources.\n\n"
            f"Return ONLY the raw JSON array. No markdown fences. No explanation."
        )
        resp = model.generate_content(prompt)
        raw = resp.text.strip()
        # Strip markdown fences if present
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[-1]
            if raw.endswith("```"):
                raw = raw[:-3].strip()
        items = _json.loads(raw)
        if not isinstance(items, list):
            return []

        results: list[dict] = []
        for item in items[:5]:
            results.append({
                "title": item.get("title", "Social Buzz"),
                "url": "#",
                "source": item.get("source", "Social Media"),
                "date": _date.today().strftime("%b %d, %Y"),
                "snippet": item.get("snippet", ""),
                "source_type": "ai_social",
                "_sentiment_hint": item.get("sentiment", ""),
            })
        return results
    except Exception:
        return []


def _hf_summarize(text: str, max_len: int = 120) -> str:
    """Use HuggingFace Inference API for a quick one-line summary."""
    if not HF_TOKEN or len(text) < 60:
        return ""
    try:
        resp = _requests.post(
            "https://api-inference.huggingface.co/models/facebook/bart-large-cnn",
            headers={"Authorization": f"Bearer {HF_TOKEN}"},
            json={"inputs": text[:1024], "parameters": {"max_length": max_len, "min_length": 30}},
            timeout=20,
        )
        data = resp.json()
        if isinstance(data, list) and data:
            return data[0].get("summary_text", "")
    except Exception:
        pass
    return ""


# ══════════════════════════════════════════════════════════════════════════════
#  STREAMLIT UI
# ══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="SaaSquatch - AI News & Social Intelligence",
    page_icon="📡",
    layout="wide",
)

# ── Dark sidebar CSS ─────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    [data-testid="stSidebar"] {
        background-color: #0e1117;
    }
    [data-testid="stSidebar"] * {
        color: #fafafa !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Sidebar settings ──────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📡 SaaSquatch")
    st.caption("AI News & Social Intelligence")
    st.divider()

    # ── .env key status indicators ─────────────────────────────────────
    _gk = "✅" if GOOGLE_API_KEY else "❌"
    _hk = "✅" if HF_TOKEN else "❌"
    st.markdown(
        f'<div style="font-size:0.82rem;color:#888;line-height:1.7;">'
        f'<b style="color:#a0aec0;">🔐 Env Keys (from .env)</b><br>'
        f'{_gk} Google / Gemini API<br>'
        f'{_hk} HuggingFace Token</div>',
        unsafe_allow_html=True,
    )
    st.divider()

    # ── News API keys (sidebar, persisted) ────────────────────────────
    if "_keys_loaded" not in st.session_state:
        _saved = _load_saved_keys()
        for _k in _KEY_FIELDS:
            if _k in _saved and _saved[_k]:
                st.session_state[_k] = _saved[_k]
        st.session_state["_keys_loaded"] = True

    newsdata_key = st.text_input(
        "📰 Newsdata.io API Key",
        type="password",
        key="newsdata_key",
        help="Saved locally. Free tier: 200 credits/day.",
    )
    newsapi_key = st.text_input(
        "📰 NewsAPI.org API Key",
        type="password",
        key="newsapi_key",
        help="Saved locally. Free tier: 100 requests/day.",
    )
    news_source = st.selectbox(
        "📡 News Provider",
        options=["Newsdata.io", "NewsAPI.org"],
        index=0,
        key="news_source",
        help="Which news API to query.",
    )

    st.divider()

    # ── Source toggles ─────────────────────────────────────────────────
    st.markdown('<b style="color:#a0aec0;font-size:0.85rem;">📌 Sources to include</b>', unsafe_allow_html=True)
    _inc_news = st.checkbox("News API", value=True, help="Newsdata.io or NewsAPI.org")
    _inc_reddit = st.checkbox("Reddit", value=True, help="Curated subreddits only")
    _inc_social = st.checkbox("Social (AI / Gemini)", value=bool(GOOGLE_API_KEY), help="Gemini – verified accounts only")

    st.divider()

    # ── Channel verticals (curated) ────────────────────────────────────
    st.markdown('<b style="color:#a0aec0;font-size:0.85rem;">📡 Channel Verticals</b>', unsafe_allow_html=True)
    st.caption("Only certified, top-tier channels per vertical.")
    _sel_verticals = st.multiselect(
        "Verticals",
        options=CHANNEL_VERTICALS,
        default=CHANNEL_VERTICALS,
        label_visibility="collapsed",
        help="Select which verticals to pull Reddit & social data from.",
    )

    # Show what's included
    if _sel_verticals:
        _vert_detail: list[str] = []
        for _vv in _sel_verticals:
            _subs = REDDIT_CHANNELS.get(_vv, [])
            _vert_detail.append(
                f'<b style="color:#e2e8f0;">{_vv}</b>: '
                f'{len(_subs)} subreddits · '
                f'{sum(len(v) for v in SOCIAL_CHANNELS.get(_vv, {}).values())} social accounts'
            )
        st.markdown(
            '<div style="font-size:0.76rem;color:#666;line-height:1.7;margin-top:4px;">'
            + "<br>".join(_vert_detail) + "</div>",
            unsafe_allow_html=True,
        )

    _current_keys = {k: st.session_state.get(k, "") for k in _KEY_FIELDS}
    _save_keys(_current_keys)

    st.divider()
    st.caption("Built for the Private Equity technical assessment.")

# ══════════════════════════════════════════════════════════════════════════════
#  AI NEWS – Enriched Sales Signal Feed
# ══════════════════════════════════════════════════════════════════════════════

# Signal keyword mapping for tagging
SIGNAL_RULES: dict[str, tuple[str, str]] = {
    "funding":      ("💸", "Funding"),
    "raised":       ("💸", "Funding"),
    "series":       ("💸", "Funding"),
    "investment":   ("💸", "Funding"),
    "acquired":     ("🤝", "M&A"),
    "acquisition":  ("🤝", "M&A"),
    "merger":       ("🤝", "M&A"),
    "merge":        ("🤝", "M&A"),
    "launched":     ("🚀", "Product Launch"),
    "new product":  ("🚀", "Product Launch"),
    "announces":    ("🚀", "Product Launch"),
    "release":      ("🚀", "Product Launch"),
    "layoffs":      ("⚠️", "Layoffs"),
    "laid off":     ("⚠️", "Layoffs"),
    "fired":        ("⚠️", "Layoffs"),
    "restructuring":("⚠️", "Layoffs"),
    "partnership":  ("🔗", "Partnership"),
    "partners":     ("🔗", "Partnership"),
    "ipo":          ("📈", "IPO"),
    "public offering":("📈", "IPO"),
    "revenue":      ("💰", "Revenue"),
    "earnings":     ("💰", "Revenue"),
    "expansion":    ("🌍", "Expansion"),
    "expands":      ("🌍", "Expansion"),
}


def _get_sentiment(text: str) -> tuple[str, str, str]:
    """Return (emoji, label, css_color) based on TextBlob polarity."""
    polarity = TextBlob(text).sentiment.polarity
    if polarity > 0.1:
        return "🟢", "Positive", "#4caf50"
    elif polarity < -0.1:
        return "🔴", "Negative", "#f44336"
    return "⚪", "Neutral", "#9e9e9e"


def _get_signal_tags(text: str) -> list[tuple[str, str]]:
    """Return de-duplicated list of (emoji, label) signal tags found in text."""
    text_lower = text.lower()
    seen_labels: set[str] = set()
    tags: list[tuple[str, str]] = []
    for keyword, (emoji, label) in SIGNAL_RULES.items():
        if keyword in text_lower and label not in seen_labels:
            seen_labels.add(label)
            tags.append((emoji, label))
    return tags


# Source-type colour mapping for the left-border accent
_SOURCE_COLORS: dict[str, str] = {
    "news": "#6366f1",       # indigo  – News API
    "reddit": "#ff4500",     # reddit orange
    "ai_social": "#1da1f2", # twitter blue
}

_SOURCE_ICONS: dict[str, str] = {
    "news": "📰",
    "reddit": "🤖",
    "ai_social": "📱",
}


def _render_news_card(
    title: str,
    url: str,
    source: str,
    date: str,
    snippet: str,
    sentiment_emoji: str,
    sentiment_label: str,
    sentiment_color: str,
    tags: list[tuple[str, str]],
    index: int = 0,
    source_type: str = "news",
) -> str:
    """Return an HTML card string for a single news / social article."""
    safe_title = _html.escape(title)
    safe_snippet = _html.escape(snippet)
    safe_source = _html.escape(source)
    safe_date = _html.escape(date)
    accent = _SOURCE_COLORS.get(source_type, "#6366f1")
    icon = _SOURCE_ICONS.get(source_type, "📰")

    # Build tag badges
    tag_html = ""
    for emoji, label in tags:
        tag_html += (
            f'<span style="display:inline-block;padding:3px 10px;margin:2px 4px 2px 0;'
            f'border-radius:12px;font-size:0.75rem;font-weight:600;'
            f'background:rgba(255,255,255,0.08);border:1px solid rgba(255,255,255,0.15);'
            f'color:#e0e0e0;">{emoji} {label}</span>'
        )
    if not tag_html:
        fallback_label = {"news": "General News", "reddit": "Reddit Post", "ai_social": "Social Buzz"}.get(source_type, "General")
        tag_html = (
            f'<span style="display:inline-block;padding:3px 10px;margin:2px 4px 2px 0;'
            f'border-radius:12px;font-size:0.75rem;font-weight:600;'
            f'background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.1);'
            f'color:#888;">{icon} {fallback_label}</span>'
        )

    # Source-type pill
    src_pill = (
        f'<span style="display:inline-block;padding:2px 8px;border-radius:8px;'
        f'font-size:0.68rem;font-weight:700;background:{accent};color:#fff;'
        f'margin-right:6px;letter-spacing:0.3px;">{icon} {source_type.replace("ai_social","Social").replace("news","News").replace("reddit","Reddit").upper()}</span>'
    )

    card_id = f"news-card-{index}"
    link_tag = (
        f'<a href="{url}" target="_blank" rel="noopener noreferrer" '
        f'style="font-size:1.1rem;font-weight:700;color:#e2e8f0;text-decoration:none;line-height:1.4;">'
        f'{safe_title}</a>'
    ) if url and url != "#" else (
        f'<span style="font-size:1.1rem;font-weight:700;color:#e2e8f0;line-height:1.4;">{safe_title}</span>'
    )

    return f"""<div class="sq-news-card" id="{card_id}" style="border-left:3px solid {accent};">
<div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:10px;">
<span>{src_pill}<span style="font-size:0.8rem;color:{sentiment_color};font-weight:600;">{sentiment_emoji} {sentiment_label}</span></span>
<span style="font-size:0.78rem;color:#888;">{safe_source} &middot; {safe_date}</span>
</div>
{link_tag}
<p style="margin:10px 0 14px 0;font-size:0.88rem;color:#a0aec0;line-height:1.55;">{safe_snippet}</p>
<div style="display:flex;flex-wrap:wrap;align-items:center;">{tag_html}</div>
</div>"""


# CSS injected once for all news cards (pure CSS hover, no JS)
_NEWS_CARD_CSS = """
<style>
.sq-news-card {
    background: linear-gradient(145deg, #1a1e2e 0%, #161922 100%);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 14px;
    padding: 22px 26px;
    margin-bottom: 16px;
    transition: border-color 0.25s ease;
}
.sq-news-card:hover {
    border-color: rgba(99,102,241,0.45);
}
.sq-news-card a:hover {
    text-decoration: underline !important;
    color: #818cf8 !important;
}
</style>
"""


def _render_ai_news_page(
    inc_news: bool, inc_reddit: bool, inc_social: bool,
    verticals: list[str] | None = None,
) -> None:
    """Complete AI News + Social page with search + enriched cards."""
    st.markdown(_NEWS_CARD_CSS, unsafe_allow_html=True)

    st.title("📡 AI News & Social Intelligence")
    st.markdown(
        "Search any company to surface **news articles**, **curated Reddit posts**, "
        "and **verified social media insights** — all enriched with "
        "**sentiment analysis** and **sales signal detection**."
    )
    st.markdown("---")

    col_search, col_results = st.columns([1, 2], gap="large")

    # ── Left column: search controls ─────────────────────────────────────
    with col_search:
        st.markdown(
            '<p style="font-size:1.05rem;font-weight:700;margin-bottom:4px;">'
            '🔍 Search Company</p>',
            unsafe_allow_html=True,
        )
        company_query = st.text_input(
            "Company name",
            placeholder="e.g. Palantir Technologies",
            label_visibility="collapsed",
        )

        news_date = st.date_input(
            "📅 News Date",
            value=_date.today(),
            max_value=_date.today(),
            min_value=_date.today() - _timedelta(days=365),
            help="Pick a date to see that day's news. Reddit & social always fetch recent.",
        )

        search_clicked = st.button("Search", type="primary", use_container_width=True)

        # Helpful tips
        st.markdown("""<div style="margin-top:24px;padding:16px;border-radius:10px;
            background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.06);
            font-size:0.82rem;color:#888;line-height:1.6;">
            <b style="color:#a0aec0;">How it works</b><br>
            ① Enter a company name &amp; pick a date<br>
            ② We fetch from <b>3 source types</b>:<br>
            &nbsp;&nbsp;• <span style="color:#6366f1;font-weight:600;">NEWS</span> — Newsdata.io / NewsAPI.org<br>
            &nbsp;&nbsp;• <span style="color:#ff4500;font-weight:600;">REDDIT</span> — curated subreddits (Tech, Entrepreneurship, Finance)<br>
            &nbsp;&nbsp;• <span style="color:#1da1f2;font-weight:600;">SOCIAL</span> — Gemini AI (verified accounts: @TechCrunch, @WSJ, @paulg …)<br>
            ③ Each result is enriched with sentiment + signal tags<br>
            ④ All sources are mixed &amp; colour-coded →<br><br>
            <span style="color:#666;">Pick verticals &amp; toggle sources in the sidebar.</span>
        </div>""", unsafe_allow_html=True)

    # ── Right column: results feed ───────────────────────────────────────
    with col_results:
        st.markdown(
            '<p style="font-size:1.05rem;font-weight:700;margin-bottom:4px;">'
            '📰 Results</p>',
            unsafe_allow_html=True,
        )

        if search_clicked and company_query.strip():
            _query = company_query.strip()
            _sel_date_str = news_date.strftime("%Y-%m-%d")
            _is_today = (news_date == _date.today())
            all_cards: list[dict] = []

            # ───── SOURCE 1: News API ─────────────────────────────────────
            if inc_news:
                _use_newsdata = news_source == "Newsdata.io"
                _active_key = newsdata_key if _use_newsdata else newsapi_key
                if _active_key:
                    with st.spinner(f"Fetching news via {news_source}…"):
                        try:
                            if _use_newsdata:
                                _nd_base = NEWSDATA_API_BASE if _is_today else NEWSDATA_ARCHIVE_BASE
                                _nd_params: dict[str, Any] = {
                                    "apikey": _active_key, "q": _query,
                                    "language": "en", "size": 10, "removeduplicate": 1,
                                }
                                if not _is_today:
                                    _nd_params["from_date"] = _sel_date_str
                                    _nd_params["to_date"] = _sel_date_str
                                resp = _requests.get(_nd_base, params=_nd_params, timeout=15)
                                data = resp.json()
                                if data.get("status") != "success":
                                    raise ValueError(data.get("results", {}).get("message", data.get("message", "API error")))
                                raw = data.get("results", [])
                            else:
                                resp = _requests.get(NEWSAPI_API_BASE, params={
                                    "apiKey": _active_key, "q": _query, "language": "en",
                                    "sortBy": "publishedAt", "pageSize": 10,
                                    "from": _sel_date_str, "to": _sel_date_str,
                                }, timeout=15)
                                data = resp.json()
                                if data.get("status") != "ok":
                                    raise ValueError(data.get("message", "API error"))
                                raw = data.get("articles", [])
                        except Exception as exc:
                            st.warning(f"News API: {exc}")
                            raw = []

                        for art in (raw or []):
                            if _use_newsdata:
                                title = art.get("title", "Untitled")
                                url = art.get("link", "#")
                                source = art.get("source_name", art.get("source_id", "Unknown"))
                                rd = art.get("pubDate", "")
                                try:
                                    date_str = _dt.strptime(rd, "%Y-%m-%d %H:%M:%S").strftime("%b %d, %Y")
                                except Exception:
                                    date_str = rd[:16] if rd else "—"
                                snippet = (art.get("description") or art.get("content") or "")[:300]
                            else:
                                title = art.get("title", "Untitled")
                                url = art.get("url", "#")
                                source = (art.get("source") or {}).get("name", "Unknown")
                                rd = art.get("publishedAt", "")
                                try:
                                    date_str = _dt.fromisoformat(rd.replace("Z", "+00:00")).strftime("%b %d, %Y")
                                except Exception:
                                    date_str = rd[:10] if rd else "—"
                                snippet = (art.get("description") or art.get("content") or "")[:300]

                            atxt = f"{title} {snippet}"
                            api_sent = art.get("sentiment") if _use_newsdata else None
                            if api_sent == "positive":
                                se, sl, sc = "🟢", "Positive", "#4caf50"
                            elif api_sent == "negative":
                                se, sl, sc = "🔴", "Negative", "#f44336"
                            elif api_sent == "neutral":
                                se, sl, sc = "⚪", "Neutral", "#9e9e9e"
                            else:
                                se, sl, sc = _get_sentiment(atxt)
                            api_tags = art.get("ai_tag") if _use_newsdata else None
                            tags = [("🏷️", t.title()) for t in api_tags[:4]] if api_tags and isinstance(api_tags, list) else _get_signal_tags(atxt)
                            all_cards.append({
                                "title": title, "url": url, "source": source,
                                "date": date_str, "snippet": snippet,
                                "s_emoji": se, "s_label": sl, "s_color": sc,
                                "tags": tags, "source_type": "news",
                            })
                else:
                    st.info(f"Add your **{news_source}** API key in the sidebar to include news articles.")

            # ───── SOURCE 2: Reddit ───────────────────────────────────────
            if inc_reddit:
                with st.spinner("Searching curated Reddit channels…"):
                    reddit_posts = _fetch_reddit(_query, verticals=verticals)
                for rp in reddit_posts:
                    atxt = f"{rp['title']} {rp['snippet']}"
                    se, sl, sc = _get_sentiment(atxt)
                    tags = _get_signal_tags(atxt)
                    all_cards.append({
                        **rp,
                        "s_emoji": se, "s_label": sl, "s_color": sc,
                        "tags": tags,
                    })

            # ───── SOURCE 3: Gemini Social Digest ─────────────────────────
            if inc_social:
                if GOOGLE_API_KEY:
                    with st.spinner("Fetching verified social intelligence via Gemini…"):
                        social_items = _gemini_social_digest(_query, verticals=verticals)
                    for si in social_items:
                        hint = si.pop("_sentiment_hint", "")
                        if hint == "positive":
                            se, sl, sc = "🟢", "Positive", "#4caf50"
                        elif hint == "negative":
                            se, sl, sc = "🔴", "Negative", "#f44336"
                        else:
                            atxt = f"{si['title']} {si['snippet']}"
                            se, sl, sc = _get_sentiment(atxt)
                        tags = _get_signal_tags(f"{si['title']} {si['snippet']}")
                        all_cards.append({
                            **si,
                            "s_emoji": se, "s_label": sl, "s_color": sc,
                            "tags": tags,
                        })
                else:
                    st.info("Add **GOOGLE_API_KEY** to your `.env` file to enable Gemini social intelligence.")

            # ───── Store results ──────────────────────────────────────────
            if all_cards:
                st.session_state["news_results"] = all_cards
                st.session_state["news_query"] = _query
                st.session_state["news_date"] = news_date.strftime("%b %d, %Y")
            else:
                st.session_state["news_results"] = []
                st.warning("No results found from any source. Try a different query.")

        # ── Render persisted results ─────────────────────────────────────
        if "news_results" in st.session_state and st.session_state["news_results"]:
            _q = st.session_state.get('news_query', '')
            _d = st.session_state.get('news_date', '')
            results = st.session_state["news_results"]
            _counts = {}
            for r in results:
                st_key = r.get("source_type", "news")
                _counts[st_key] = _counts.get(st_key, 0) + 1
            count_str = " · ".join(
                f"{_SOURCE_ICONS.get(k, '')} {v}" for k, v in _counts.items()
            )
            st.caption(f"**{len(results)}** results for **{_q}** on **{_d}** — {count_str}")

            for idx, art in enumerate(results):
                card_html = _render_news_card(
                    title=art["title"],
                    url=art["url"],
                    source=art["source"],
                    date=art["date"],
                    snippet=art["snippet"],
                    sentiment_emoji=art["s_emoji"],
                    sentiment_label=art["s_label"],
                    sentiment_color=art["s_color"],
                    tags=art["tags"],
                    index=idx,
                    source_type=art.get("source_type", "news"),
                )
                st.markdown(card_html, unsafe_allow_html=True)
        elif not (search_clicked and company_query.strip()):
            st.markdown(
                """<div style="text-align:center;padding:60px 20px;color:#555;">
                <p style="font-size:2.5rem;margin-bottom:8px;">🔎</p>
                <p style="font-size:1rem;">Enter a company name and click <b>Search</b>
                to surface news + social intelligence.</p>
                </div>""",
                unsafe_allow_html=True,
            )


# ── Render the AI News page directly ──────────────────────────────────────────
_render_ai_news_page(_inc_news, _inc_reddit, _inc_social, verticals=_sel_verticals)
