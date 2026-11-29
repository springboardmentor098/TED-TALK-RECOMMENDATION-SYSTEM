"""Futuristic dark theme for the TED Talks Streamlit app: hover reveals, glow, interactive charts."""

from __future__ import annotations

import html

import matplotlib.pyplot as plt
import streamlit as st
import streamlit.components.v1 as components

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Manrope:wght@400;600;700&display=swap');
:root {
    --void: #080a12; --panel: #101426; --line: #1f2740; --text: #e6e9f2; --mute: #8b95ad;
    --red: #e62b1e; --cyan: #22d3ee;
    --display: 'Space Grotesk', 'Segoe UI', system-ui, sans-serif;
    --body: 'Manrope', 'Segoe UI', system-ui, sans-serif;
}
html, body, .stApp, [data-testid="stMarkdownContainer"] { font-family: var(--body); }
.stApp {
    color: var(--text);
    background:
        radial-gradient(1100px 560px at 88% -8%, rgba(230,43,30,.20), transparent 60%),
        radial-gradient(900px 500px at 0% 0%, rgba(34,211,238,.10), transparent 55%),
        linear-gradient(rgba(255,255,255,.025) 1px, transparent 1px) 0 0 / 44px 44px,
        linear-gradient(90deg, rgba(255,255,255,.025) 1px, transparent 1px) 0 0 / 44px 44px,
        var(--void);
}
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"], section.main > div { max-width: 1280px; padding-top: 1.5rem; }
h1, h2, h3, h4, h5 { font-family: var(--display); letter-spacing: -.02em; color: #fff; }
[data-testid="stSidebar"] { background: var(--panel); border-right: 1px solid var(--line); }

/* Hero: spinning orbital ring */
.ted-hero {
    position: relative; overflow: hidden; border-radius: 22px; margin-bottom: 1.5rem;
    padding: clamp(1.75rem, 5vw, 3.5rem); border: 1px solid var(--line);
    background: linear-gradient(120deg, rgba(16,20,38,.9), rgba(16,20,38,.55));
}
.ted-hero::after {
    content: ""; position: absolute; right: -110px; top: 50%; width: 380px; height: 380px; margin-top: -190px;
    border-radius: 50%; background: conic-gradient(var(--red), #ff8a3d, var(--cyan), var(--red));
    -webkit-mask: radial-gradient(circle, transparent 58%, #000 60%); mask: radial-gradient(circle, transparent 58%, #000 60%);
    filter: drop-shadow(0 0 22px rgba(230,43,30,.55)); animation: spin 18s linear infinite;
}
@keyframes spin { to { transform: rotate(360deg); } }
.ted-hero .eyebrow { display: none; }
.ted-hero h1 { position: relative; z-index: 1; max-width: 32rem; margin: 0; color: #fff !important;
    font-size: clamp(2.2rem, 5vw, 3.6rem); font-weight: 700; line-height: 1.05; }
.ted-hero .lede { position: relative; z-index: 1; max-width: 30rem; margin: .9rem 0 0; color: var(--mute); font-size: 1.05rem; }
.ted-kicker { color: var(--cyan); font-size: .75rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; }

/* Pill navigation */
div[role="radiogroup"] { gap: .45rem; flex-wrap: wrap; }
div[role="radiogroup"] > label {
    background: var(--panel); border: 1px solid var(--line); border-radius: 999px; margin: 0;
    padding: .35rem 1rem; cursor: pointer; transition: border-color .15s, box-shadow .15s, transform .15s;
}
div[role="radiogroup"] > label > div:first-child { display: none; }
div[role="radiogroup"] > label:hover { border-color: var(--cyan); box-shadow: 0 0 16px rgba(34,211,238,.3); transform: translateY(-1px); }
div[role="radiogroup"] > label:has(input:checked) { background: linear-gradient(90deg, var(--red), #ff5a3d); border-color: transparent; }
div[role="radiogroup"] > label:has(input:checked) * { color: #fff !important; }

/* Panels glow on hover */
[data-testid="stVerticalBlockBorderWrapper"], [data-testid="stMetric"] {
    background: rgba(16,20,38,.82); border: 1px solid var(--line) !important; border-radius: 16px !important;
    transition: border-color .2s, box-shadow .2s, transform .2s;
}
[data-testid="stVerticalBlockBorderWrapper"]:hover, [data-testid="stMetric"]:hover {
    border-color: rgba(230,43,30,.7) !important; box-shadow: 0 0 0 1px rgba(230,43,30,.25), 0 10px 40px rgba(230,43,30,.18); transform: translateY(-2px);
}
[data-testid="stMetric"] { padding: .8rem 1rem; }
[data-testid="stMetricValue"] { font-family: var(--display); font-weight: 700; color: var(--cyan); }

/* Talk card: hover to read the description */
.tcard { position: relative; }
.tcard .top { display: flex; justify-content: space-between; color: var(--mute); font-size: .78rem; }
.tcard .rank { color: var(--cyan); font-weight: 700; }
.tcard h4 { margin: .35rem 0 .55rem; font-size: 1.1rem; line-height: 1.25; }
.tcard .spk { display: flex; align-items: center; gap: .55rem; font-weight: 600; }
.avatar { width: 28px; height: 28px; border-radius: 50%; display: grid; place-items: center; font-size: .68rem; color: #fff;
    background: linear-gradient(135deg, var(--red), #ff8a3d); }
.tcard .meta { color: var(--mute); font-size: .8rem; margin: .35rem 0 .75rem; }
.meter { height: 6px; border-radius: 99px; background: #1b2240; overflow: hidden; }
.meter i { display: block; height: 100%; border-radius: 99px; background: linear-gradient(90deg, var(--cyan), var(--red)); }
.tcard .score { display: flex; justify-content: space-between; color: var(--mute); font-size: .78rem; margin-top: .35rem; }
.reveal { position: absolute; inset: 0; padding: .6rem .2rem; background: rgba(8,10,18,.97); border-radius: 10px;
    opacity: 0; pointer-events: none; transition: opacity .2s; overflow: hidden; }
[data-testid="stVerticalBlockBorderWrapper"]:hover .reveal { opacity: 1; }
.reveal p { margin: 0 0 .6rem; color: #cfd6e6; font-size: .88rem; display: -webkit-box;
    -webkit-line-clamp: 6; -webkit-box-orient: vertical; overflow: hidden; }
.ted-tags { display: flex; flex-wrap: wrap; gap: .35rem; margin: .4rem 0; }
.ted-tag { background: rgba(34,211,238,.1); border: 1px solid rgba(34,211,238,.3); border-radius: 6px; color: var(--cyan); font-size: .72rem; padding: .15rem .5rem; }
@media (hover: none) { .reveal { position: static; opacity: 1; background: none; padding: .6rem 0 0; } }

/* Buttons */
.stButton > button, .stLinkButton a {
    background: var(--panel); border: 1px solid var(--line); border-radius: 10px; font-weight: 600;
    transition: border-color .15s, box-shadow .15s, transform .15s;
}
.stButton > button:hover, .stLinkButton a:hover { border-color: var(--cyan); color: #fff; box-shadow: 0 0 18px rgba(34,211,238,.35); transform: translateY(-1px); }
:focus-visible { outline: 2px solid var(--cyan) !important; outline-offset: 2px; }

@media (max-width: 700px) { .ted-hero::after { width: 220px; height: 220px; margin-top: 0; top: 70%; right: -90px; opacity: .6; } }
@media (prefers-reduced-motion: reduce) { * { transition: none !important; animation: none !important; } }
</style>
"""


def apply_chart_theme() -> None:
    """Dark-friendly defaults for any matplotlib chart left in the app."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif", "axes.spines.top": False, "axes.spines.right": False,
            "axes.edgecolor": "#1f2740", "axes.labelcolor": "#8b95ad", "text.color": "#cbd5e1",
            "xtick.color": "#8b95ad", "ytick.color": "#8b95ad", "figure.facecolor": "none",
            "axes.facecolor": "none", "savefig.transparent": True,
        }
    )


def talk_card_html(*, rank, title, speaker, meta, tags, desc, score, score_label, source="", rating=None) -> str:
    """One recommendation card. Built on a single line so Markdown never treats it as a code block."""
    e = html.escape
    initials = "".join(p[0] for p in speaker.split()[:2]).upper() or "TED"
    try:
        s = float(score)
    except (TypeError, ValueError):
        s = float("nan")
    meter = ""
    if s == s:
        star = ""
        try:
            star = f" · est. {float(rating):.1f}/5" if float(rating) == float(rating) else ""
        except (TypeError, ValueError):
            pass
        meter = (f'<div class="meter"><i style="width:{max(0.0, min(1.0, s)) * 100:.0f}%"></i></div>'
                 f'<div class="score"><span>{e(score_label)}{star}</span><b>{s:.2f}</b></div>')
    chips = "".join(f'<span class="ted-tag">{e(t)}</span>' for t in tags)
    return (f'<div class="tcard"><div class="top"><span class="rank">#{rank}</span><span>{e(source or "Recommended for you")}</span></div>'
            f'<h4>{e(str(title))}</h4><div class="spk"><span class="avatar">{e(initials)}</span>{e(speaker)}</div>'
            f'<div class="meta">{e(meta)}</div>{meter}'
            f'<div class="reveal"><p>{e(desc or "No description available.")}</p><div class="ted-tags">{chips}</div></div></div>')


def _style(fig, height: int):
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Space Grotesk, sans-serif", color="#cbd5e1"), margin=dict(l=0, r=10, t=10, b=0),
        hoverlabel=dict(bgcolor="#101426", font_color="#fff", bordercolor="#22d3ee"),
        xaxis=dict(gridcolor="#1f2740", zeroline=False), yaxis=dict(gridcolor="#1f2740", zeroline=False),
    )
    return fig


def plot_scores(df, col: str, xlabel: str) -> None:
    """Horizontal bars; hover shows the full title and exact score. Needs: pip install plotly"""
    import plotly.express as px

    d = df.reset_index()
    fig = px.bar(d.iloc[::-1], x=col, y="title", orientation="h", color=col, color_continuous_scale=["#22d3ee", "#e62b1e"])
    fig.update_traces(hovertemplate="<b>%{y}</b><br>" + xlabel + ": %{x:.3f}<extra></extra>")
    fig.update_layout(coloraxis_showscale=False, xaxis_title=xlabel, yaxis_title=None)
    st.plotly_chart(_style(fig, 80 + 46 * len(d)), use_container_width=True)


def plot_metrics(df) -> None:
    """Grouped model-comparison bars; hover shows model, metric and score."""
    import plotly.express as px

    long = df.reset_index(names="Model").melt(id_vars="Model", var_name="Metric", value_name="Score")
    fig = px.bar(long, x="Model", y="Score", color="Metric", barmode="group", color_discrete_sequence=["#e62b1e", "#22d3ee", "#f59e0b"])
    fig.update_traces(hovertemplate="<b>%{x}</b><br>%{fullData.name}: %{y:.3f}<extra></extra>")
    fig.update_layout(yaxis_range=[0, 1], xaxis_title=None, legend_title=None, legend_orientation="h", legend_y=1.12)
    st.plotly_chart(_style(fig, 380), use_container_width=True)


def plot_stacked(df) -> None:
    """Stacked horizontal bars (content vs listener signal); hover shows each part's contribution."""
    import plotly.express as px

    long = df.iloc[::-1].reset_index(names="Talk").melt(id_vars="Talk", var_name="Signal", value_name="Weighted score")
    fig = px.bar(long, x="Weighted score", y="Talk", color="Signal", orientation="h", barmode="stack", color_discrete_sequence=["#e62b1e", "#22d3ee"])
    fig.update_traces(hovertemplate="<b>%{y}</b><br>%{fullData.name}: %{x:.3f}<extra></extra>")
    fig.update_layout(xaxis_title="Weighted ranking score contribution", yaxis_title=None, legend_title=None, legend_orientation="h", legend_y=1.15)
    st.plotly_chart(_style(fig, 80 + 46 * len(df)), use_container_width=True)


CSS_FX = """
<style>
.stApp { isolation: isolate; }
.stApp::before { content: ""; position: fixed; inset: -20%; z-index: -1; pointer-events: none; animation: drift 22s ease-in-out infinite alternate;
    background: radial-gradient(600px 400px at 20% 30%, rgba(230,43,30,.17), transparent 60%),
                radial-gradient(700px 500px at 80% 70%, rgba(34,211,238,.14), transparent 60%),
                radial-gradient(500px 400px at 60% 10%, rgba(139,92,246,.13), transparent 60%); }
@keyframes drift { to { transform: translate(4%, -3%) scale(1.08); } }
#cursor-glow { position: fixed; top: 0; left: 0; width: 400px; height: 400px; border-radius: 50%; pointer-events: none; z-index: 0;
    background: radial-gradient(circle, rgba(34,211,238,.12), transparent 62%); mix-blend-mode: screen; transition: transform .12s ease-out; }
div[data-testid="stElementContainer"]:has(iframe[height="0"]) { position: absolute; width: 0; height: 0; overflow: hidden; margin: 0; }

/* Glass cards with gradient edge and a spotlight that follows the cursor */
[data-testid="stVerticalBlockBorderWrapper"] {
    position: relative; backdrop-filter: blur(14px); border: 1px solid transparent !important;
    background: linear-gradient(rgba(14,18,34,.78), rgba(14,18,34,.78)) padding-box,
                linear-gradient(135deg, rgba(34,211,238,.45), rgba(255,255,255,.04) 45%, rgba(230,43,30,.5)) border-box !important;
}
[data-testid="stVerticalBlockBorderWrapper"]::before {
    content: ""; position: absolute; inset: 0; border-radius: inherit; pointer-events: none; opacity: 0; transition: opacity .25s;
    background: radial-gradient(380px circle at var(--mx, 50%) var(--my, 50%), rgba(34,211,238,.17), transparent 55%);
}
[data-testid="stVerticalBlockBorderWrapper"]:hover::before { opacity: 1; }
[data-testid="stVerticalBlockBorderWrapper"]:hover {
    transform: perspective(900px) rotateX(var(--rx, 0deg)) rotateY(var(--ry, 0deg)) translateY(-3px) !important;
    box-shadow: 0 18px 50px rgba(230,43,30,.22), 0 0 30px rgba(34,211,238,.12) !important;
}

/* Hero */
.ted-hero { backdrop-filter: blur(10px); border: 1px solid transparent;
    background: linear-gradient(120deg, rgba(16,20,38,.78), rgba(16,20,38,.35)) padding-box,
                linear-gradient(120deg, rgba(34,211,238,.55), rgba(230,43,30,.55)) border-box; }
.ted-hero h1 { font-size: clamp(2.6rem, 6vw, 4.6rem); color: transparent !important; -webkit-text-fill-color: transparent;
    background: linear-gradient(90deg, #fff 0%, #9be7ff 40%, #ff7a5c 70%, #fff 100%) 0 0 / 200% auto;
    -webkit-background-clip: text; background-clip: text; animation: shine 9s linear infinite; }
@keyframes shine { to { background-position: 200% center; } }
.hud { position: relative; z-index: 1; display: flex; flex-wrap: wrap; gap: .6rem; margin-top: 1.4rem; }
.hud span { padding: .4rem .9rem; border-radius: 999px; border: 1px solid rgba(34,211,238,.3); background: rgba(34,211,238,.07); color: var(--mute); font-size: .85rem; }
.hud b { color: var(--cyan); font-family: var(--display); font-size: 1rem; margin-right: .3rem; }

/* Neon controls */
div[role="radiogroup"] > label:has(input:checked) { box-shadow: 0 0 26px rgba(230,43,30,.55); }
.stButton > button:hover, .stLinkButton a:hover { background: linear-gradient(90deg, rgba(34,211,238,.18), rgba(230,43,30,.2)); }
::-webkit-scrollbar { width: 8px; } ::-webkit-scrollbar-thumb { background: #26304f; border-radius: 8px; }
@media (prefers-reduced-motion: reduce) { *::before, *::after { animation: none !important; } .ted-hero h1 { animation: none !important; } }
</style>
"""

FX_JS = '''
<script>
(function () {
  var d = window.parent.document;
  if (d.__fx) return;
  d.__fx = 1;
  var g = d.createElement("div");
  g.id = "cursor-glow";
  d.body.appendChild(g);
  d.addEventListener("mousemove", function (e) {
    g.style.transform = "translate(" + (e.clientX - 200) + "px," + (e.clientY - 200) + "px)";
    var c = e.target.closest && e.target.closest('[data-testid="stVerticalBlockBorderWrapper"]');
    if (!c) return;
    var r = c.getBoundingClientRect(), px = (e.clientX - r.left) / r.width, py = (e.clientY - r.top) / r.height, t = r.width < 700 ? 6 : 0;
    c.style.setProperty("--mx", (e.clientX - r.left) + "px");
    c.style.setProperty("--my", (e.clientY - r.top) + "px");
    c.style.setProperty("--rx", ((py - 0.5) * -t) + "deg");
    c.style.setProperty("--ry", ((px - 0.5) * t) + "deg");
  });
})();
</script>
'''


def inject_styles() -> None:
    st.markdown(CSS + CSS_FX, unsafe_allow_html=True)
    components.html(FX_JS, height=0)


def _views_label(v: float) -> str:
    return f"{v / 1e6:.1f}M views" if v >= 1e6 else f"{v / 1e3:.0f}K views" if v >= 1e3 else f"{int(v)} views"


def plot_orbit(seed_title: str, recs, score_col: str = "similarity_score") -> None:
    """Selected talk in the centre; more similar talks orbit closer, bubble size = views. Hover for details."""
    import math

    import pandas as pd
    import plotly.graph_objects as go

    d = recs.reset_index(drop=True)
    n = len(d)
    if n == 0:
        return
    score = pd.to_numeric(d[score_col], errors="coerce").fillna(0.0)
    views = pd.to_numeric(d["views"], errors="coerce").fillna(0.0) if "views" in d else pd.Series(0.0, index=d.index)
    speaker = d["main_speaker"].astype(str) if "main_speaker" in d else pd.Series("", index=d.index)
    lo, hi = float(score.min()), float(score.max())
    xs, ys, sizes, custom = [], [], [], []
    vmax = max(float(views.max()), 1.0)
    for i in range(n):
        rel = (float(score[i]) - lo) / (hi - lo + 1e-9)
        r, ang = 1.0 - 0.6 * rel, math.pi / 2 + 2 * math.pi * i / n
        xs.append(r * math.cos(ang))
        ys.append(r * math.sin(ang))
        sizes.append(24 + 30 * math.sqrt(float(views[i]) / vmax))
        custom.append([str(d["title"][i]), speaker[i], float(score[i]), _views_label(float(views[i]))])
    fig = go.Figure()
    for r in (0.4, 0.7, 1.0):
        fig.add_shape(type="circle", x0=-r, y0=-r, x1=r, y1=r, line=dict(color="#1f2740", dash="dot"))
    line_x, line_y = [], []
    for x, y in zip(xs, ys):
        line_x += [0, x, None]
        line_y += [0, y, None]
    fig.add_trace(go.Scatter(x=line_x, y=line_y, mode="lines", line=dict(color="rgba(34,211,238,.25)", width=1), hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=xs, y=ys, mode="markers+text", text=[f"#{i + 1}" for i in range(n)], textfont=dict(color="#fff", size=12),
        marker=dict(size=sizes, color=score, colorscale=[[0, "#e62b1e"], [1, "#22d3ee"]], line=dict(color="#080a12", width=2)),
        customdata=custom, hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<br>Similarity %{customdata[2]:.2f} · %{customdata[3]}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=[0], y=[0], mode="markers+text", text=["YOU"], textfont=dict(color="#fff", size=13),
        marker=dict(size=74, color="#e62b1e", line=dict(color="#fff", width=2)),
        hovertemplate="<b>" + seed_title.replace("<", "") + "</b><br>Selected talk<extra></extra>",
    ))
    fig = _style(fig, 460)
    fig.update_layout(showlegend=False)
    fig.update_xaxes(visible=False, range=[-1.3, 1.3])
    fig.update_yaxes(visible=False, range=[-1.3, 1.3], scaleanchor="x")
    st.plotly_chart(fig, use_container_width=True)


def plot_topics(talks_df, parse_tags, top: int = 24) -> None:
    """Treemap of the most common topics: tile size = number of talks, brightness = average views."""
    import pandas as pd
    import plotly.express as px

    rows = []
    for tags, views in zip(talks_df["tags"], pd.to_numeric(talks_df["views"], errors="coerce").fillna(0)):
        for tag in {str(t).strip().title() for t in parse_tags(tags) if str(t).strip()}:
            rows.append((tag, float(views)))
    if not rows:
        return
    df = pd.DataFrame(rows, columns=["Topic", "Views"]).groupby("Topic").agg(Talks=("Views", "size"), Avg=("Views", "mean")).reset_index()
    df = df.nlargest(top, "Talks")
    fig = px.treemap(df, path=["Topic"], values="Talks", color="Avg", custom_data=["Avg"], color_continuous_scale=["#1b2a5a", "#22d3ee", "#e62b1e"])
    fig.update_traces(
        marker=dict(line=dict(color="#080a12", width=3)), textfont=dict(family="Space Grotesk, sans-serif", size=16),
        hovertemplate="<b>%{label}</b><br>%{value} talks<br>%{customdata[0]:,.0f} avg views<extra></extra>",
    )
    fig = _style(fig, 420)
    fig.update_layout(coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)