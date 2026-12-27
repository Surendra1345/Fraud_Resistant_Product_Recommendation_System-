"""Product checker UI for Jupyter and Google Colab.

Type a product name or paste an Amazon link (products in the dataset only)
and see whether its rating looks trustworthy, why, and safer similar picks.

Built with ipywidgets (Jupyter's own widgets), Matplotlib's 3D toolkit
(mplot3d) and the SQLite database from ``src/build_db.py``. Nothing is fetched
from the internet.

    from src.ui import ProductChecker
    ProductChecker().show()

Colours follow the Okabe-Ito palette, which stays readable for colour-blind
viewers. The UI draws its own light panel, so it reads the same whether
Jupyter or Colab is in light or dark mode.
"""

from __future__ import annotations

import html
import textwrap

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from src import build_db as db

# --------------------------------------------------------------------------- look

COLOURS = {
    "Reliable": "#0072B2",                  # Okabe-Ito blue
    "Some suspicious activity": "#E69F00",  # Okabe-Ito orange
    "Highly suspicious": "#D55E00",         # Okabe-Ito vermilion
}
TINTS = {
    "Reliable": "#DCEBF5",
    "Some suspicious activity": "#FBEFD5",
    "Highly suspicious": "#F8E0D2",
}
SKY = "#56B4E9"
INK = "#1B1F24"
MUTED = "#5B6573"
PANEL = "#F3F5F9"
CARD = "#FFFFFF"
GREY = "#B8C0CC"

FONT = "font-family: 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;"
CARD_3D = (
    f"background:{CARD}; color:{INK}; border-radius:16px; padding:16px 18px; margin:6px 2px 14px;"
    "box-shadow: 0 1px 2px rgba(16,24,40,.08), 0 8px 16px rgba(16,24,40,.10), 0 18px 36px rgba(16,24,40,.08);"
    "transform: perspective(900px) rotateX(2deg); transform-origin: top;"
)


def _short(text, width: int = 80) -> str:
    return textwrap.shorten(str(text), width=width, placeholder="...")


def _esc(text) -> str:
    return html.escape(str(text))


def _card(inner: str, accent: str | None = None, extra: str = "") -> str:
    border = f"border-left: 8px solid {accent};" if accent else ""
    return f'<div style="{FONT}{CARD_3D}{border}{extra}">{inner}</div>'


def _pill(verdict: str) -> str:
    c = COLOURS[verdict]
    return (
        f'<span style="display:inline-block; padding:4px 12px; border-radius:999px;'
        f' background:{c}; color:white; font-weight:600; font-size:13px;'
        f' box-shadow: 0 3px 6px rgba(0,0,0,.18);">{_esc(verdict)}</span>'
    )


# --------------------------------------------------------------------------- 3D charts


def gauge_and_stars_figure(report: dict):
    """A 3D ring gauge for the reliability score and 3D bars for the stars."""
    verdict = report["verdict"]
    colour = COLOURS[verdict]
    fig = plt.figure(figsize=(9, 3.6), facecolor=CARD)

    # 3D ring gauge: a torus arc from 0 to 270 degrees, coloured up to the score
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ax.set_facecolor(CARD)
    big_r, small_r = 1.0, 0.22
    start, sweep = np.pi * 1.25, -np.pi * 1.5  # from bottom left, clockwise
    v = np.linspace(0, 2 * np.pi, 30)

    def arc(frac_from, frac_to, colour_, alpha):
        if frac_to <= frac_from:
            return
        u = start + sweep * np.linspace(frac_from, frac_to, max(int(60 * (frac_to - frac_from)), 2))
        uu, vv = np.meshgrid(u, v)
        x = (big_r + small_r * np.cos(vv)) * np.cos(uu)
        y = (big_r + small_r * np.cos(vv)) * np.sin(uu)
        z = small_r * np.sin(vv)
        ax.plot_surface(x, y, z, color=colour_, alpha=alpha, linewidth=0, antialiased=True, shade=True)

    score = float(report["reliability"]) / 100
    arc(0, score, colour, 1.0)
    arc(score, 1, GREY, 0.35)
    ax.set(xlim=(-1.05, 1.05), ylim=(-1.05, 1.05), zlim=(-0.5, 0.5))
    ax.set_box_aspect((1, 1, 0.45), zoom=1.2)
    ax.view_init(elev=55, azim=-90)
    ax.set_axis_off()
    ax.text2D(0.5, 0.56, f"{report['reliability']:.0f}", transform=ax.transAxes, ha="center",
              va="center", fontsize=26, fontweight="bold", color=colour)
    ax.text2D(0.5, 0.44, "out of 100", transform=ax.transAxes, ha="center", va="center",
              fontsize=9, color=MUTED)
    ax.text2D(0.5, 0.06, "Reliability score", transform=ax.transAxes, ha="center",
              fontsize=11, color=INK)

    # 3D bars: average stars with all ratings and without the suspicious ones
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    ax2.set_facecolor(CARD)
    raw = float(report["raw_mean"])
    clean = float(report["clean_mean"]) if pd.notna(report["clean_mean"]) else 0.0
    ax2.bar3d([0, 1.6], [0, 0], [0, 0], 0.9, 0.9, [raw, clean], color=[GREY, colour], shade=True)
    ax2.set_xticks([0.45, 2.05])
    ax2.set_xticklabels([f"all ratings\n{raw:.2f}", f"without suspicious\n{clean:.2f}"], fontsize=9)
    ax2.set_yticks([])
    ax2.set_zlim(0, 5.5)
    ax2.set_zlabel("stars", fontsize=9)
    ax2.view_init(elev=20, azim=-60)
    ax2.set_title("Average rating", fontsize=11, color=INK)
    for axis in (ax2.xaxis, ax2.yaxis, ax2.zaxis):
        axis.pane.set_facecolor((0.95, 0.96, 0.98, 1))
    fig.subplots_adjust(left=0, right=0.98, wspace=0.05)
    return fig


def accounts_figure(accounts: pd.DataFrame, raters: pd.DataFrame | None = None, title: str = ""):
    """3D map of accounts: how long they were active, how fast they rated, how hard they pushed."""
    fig = plt.figure(figsize=(8, 6), facecolor=CARD)
    ax = fig.add_subplot(projection="3d")
    ax.set_facecolor(CARD)

    def xyz(df):
        return (np.log10(df["active_span_days"] + 1),
                np.log10(df["median_gap_days"] + 0.01),
                df["max_push_dev"])

    normal = accounts[~accounts["flagged"].astype(bool)]
    flagged = accounts[accounts["flagged"].astype(bool)]
    ax.scatter(*xyz(normal), s=3, c=SKY, alpha=0.25, depthshade=True, label="normal accounts (sample)")
    ax.scatter(*xyz(flagged), s=5, c=COLOURS["Highly suspicious"], alpha=0.3, depthshade=True,
               label="flagged accounts")
    if raters is not None and len(raters):
        ok = raters[~raters["flagged"].astype(bool)]
        bad = raters[raters["flagged"].astype(bool)]
        ax.scatter(*xyz(ok), s=55, c=COLOURS["Reliable"], edgecolors=INK, linewidths=0.6,
                   label="this product's raters, normal")
        ax.scatter(*xyz(bad), s=60, c="#F0E442", marker="D", edgecolors=INK,
                   linewidths=0.6, label="this product's raters, flagged")

    ticks = [0, 1, 2, 3]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["1", "10", "100", "1000"])
    ax.set_xlabel("days active", labelpad=6)
    ax.set_yticks([-1, 0, 1, 2, 3])
    ax.set_yticklabels(["0.1", "1", "10", "100", "1000"])
    ax.set_ylabel("days between ratings", labelpad=6)
    ax.set_zlabel("largest push above\na product's average (stars)", labelpad=8)
    ax.view_init(elev=22, azim=-55)
    ax.set_title(title or "Every account in 3D: flagged ones stand apart", color=INK, fontsize=12)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((0.95, 0.96, 0.98, 1))
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- the UI


class ProductChecker:
    """Search box, link box, verdict card, 3D charts, reasons and safer picks."""

    def __init__(self, conn=None, n_background: int = 5000, seed: int = 42):
        if conn is None:
            if not db.has_all_tables():
                db.build_database()
            conn = db.connect()
        self.conn = conn
        accounts = pd.read_sql_query("SELECT * FROM account_map", conn)
        normal = accounts[accounts["flagged"] == 0]
        self.background = pd.concat(
            [normal.sample(min(n_background, len(normal)), random_state=seed),
             accounts[accounts["flagged"] == 1]]
        )
        self._build()

    # ----- layout

    def _build(self):
        full = widgets.Layout(width="100%")
        self.header = widgets.HTML(
            f'<div style="{FONT} padding:18px 20px; border-radius:18px; color:white;'
            f' background: linear-gradient(135deg, #0072B2 0%, #005A8C 55%, #003F63 100%);'
            f' box-shadow: 0 10px 24px rgba(0,63,99,.35); transform: perspective(900px) rotateX(3deg);">'
            f'<div style="font-size:22px; font-weight:700;">Is this rating trustworthy?</div>'
            f'<div style="font-size:14px; opacity:.9; margin-top:4px;">Search a product or paste an Amazon'
            f' link. You get a verdict, the reasons, and safer similar picks.</div></div>'
        )
        self.query = widgets.Text(placeholder="Product name, e.g. mechanical keyboard", layout=full)
        self.search_btn = widgets.Button(description="Search", icon="search", layout=widgets.Layout(width="140px"))
        self.search_btn.style.button_color = COLOURS["Reliable"]
        self.link = widgets.Text(placeholder="Or paste an Amazon product link", layout=full)
        self.link_btn = widgets.Button(description="Check link", icon="link", layout=widgets.Layout(width="140px"))
        self.link_btn.style.button_color = SKY
        for b in (self.search_btn, self.link_btn):
            b.style.font_weight = "bold"
        self.search_btn.on_click(lambda _: self.search(self.query.value))
        self.link_btn.on_click(lambda _: self.search(self.link.value))

        self.message = widgets.HTML()
        self.matches = widgets.VBox(layout=full)
        self.result = widgets.VBox(layout=full)

        examples = self._example_buttons()
        self.app = widgets.VBox(
            [
                self.header,
                widgets.HBox([self.query, self.search_btn], layout=full),
                widgets.HBox([self.link, self.link_btn], layout=full),
                examples,
                self.message,
                self.matches,
                self.result,
            ],
            layout=widgets.Layout(width="100%", padding="14px"),
        )
        self.app.add_class("product-checker")
        self.style = widgets.HTML(
            f"<style>.product-checker {{ background:{PANEL}; border-radius:18px; }}"
            f".product-checker .widget-text input {{ border-radius:10px; }}"
            f".product-checker button {{ border-radius:10px !important; color:white !important;"
            f" box-shadow: 0 4px 10px rgba(16,24,40,.18); }}"
            f".product-checker button.pick, .product-checker button.match {{ color:{INK} !important; }}"
            f".product-checker button.match {{ white-space:normal; text-align:left; padding:8px 12px;"
            f" line-height:1.3; }}</style>"
        )

    def _example_buttons(self):
        worst = pd.read_sql_query(
            "SELECT parent_asin, title FROM products ORDER BY reliability, n_ratings DESC LIMIT 1", self.conn
        )
        popular = pd.read_sql_query(
            "SELECT parent_asin, title FROM products WHERE verdict = 'Reliable' ORDER BY n_ratings DESC LIMIT 1",
            self.conn,
        )
        buttons = []
        for label, df in (("Try a boosted product", worst), ("Try a popular product", popular)):
            b = widgets.Button(description=label, layout=widgets.Layout(width="auto"))
            b.style.button_color = MUTED
            asin = df["parent_asin"][0]
            b.on_click(lambda _, a=asin: self.check(a))
            buttons.append(b)
        return widgets.HBox(buttons, layout=widgets.Layout(flex_flow="row wrap", margin="4px 0"))

    def show(self):
        display(self.style, self.app)

    # ----- actions

    def _say(self, text: str, colour: str = MUTED):
        self.message.value = f'<div style="{FONT} color:{colour}; padding:6px 4px;">{text}</div>'

    def search(self, text: str):
        text = (text or "").strip()
        self.matches.children = []
        if not text:
            self._say("Type a product name or paste a link first.")
            return
        found = db.find_products(self.conn, text, limit=8)
        if found.empty:
            if db.ASIN_IN_LINK.search(text):
                self._say("That product isn't in the Video Games dataset, so it can't be checked. "
                          "The page itself is never opened.")
            else:
                self._say(f"No product matches <b>{_esc(text)}</b>. Try fewer or different words.")
            return
        if len(found) == 1:
            self._say("")
            self.check(found["parent_asin"][0])
            return
        self._say(f"{len(found)} matches, most rated first. Tap one to check it.")
        rows = []
        for r in found.itertuples():
            b = widgets.Button(
                description=f"{_short(r.title, 60)}  ·  {r.verdict}",
                tooltip=str(r.title),
                layout=widgets.Layout(width="100%", height="auto", margin="2px 0"),
            )
            b.style.button_color = TINTS[r.verdict]
            b.add_class("match")
            b.on_click(lambda _, a=r.parent_asin: self.check(a))
            rows.append(b)
        self.matches.children = rows

    def check(self, asin: str):
        """Show the verdict, 3D charts, reasons and safer picks for one product."""
        r = db.product_report(self.conn, asin)
        verdict = r["verdict"]
        colour = COLOURS[verdict]

        verdict_card = widgets.HTML(_card(
            f'<div style="font-size:12px; color:{MUTED}; letter-spacing:.04em;">PRODUCT</div>'
            f'<div style="font-size:17px; font-weight:650; margin:2px 0 10px;">{_esc(_short(r["title"], 140))}</div>'
            f'<div style="display:flex; align-items:center; gap:14px; flex-wrap:wrap;">{_pill(verdict)}'
            f'<span style="font-size:15px;">Reliability <b style="color:{colour}; font-size:22px;">'
            f'{r["reliability"]:.0f}</b> / 100</span>'
            f'<span style="font-size:13px; color:{MUTED};">{int(r["n_ratings"])} ratings · id {_esc(asin)}</span></div>',
            accent=colour,
        ))

        charts = widgets.Output()
        with charts:
            fig = gauge_and_stars_figure(r)
            display(fig)
            plt.close(fig)

        why_items = "".join(f"<li style='margin:6px 0;'>{_esc(line)}</li>" for line in r["why"])
        why_card = widgets.HTML(_card(
            f'<div style="font-size:16px; font-weight:650; margin-bottom:4px;">Why</div>'
            f'<ul style="margin:0; padding-left:20px; font-size:14px; line-height:1.45;">{why_items}</ul>'
            f'<div style="font-size:12px; color:{MUTED}; margin-top:8px;">These are suspicious patterns,'
            f' not proven fraud.</div>',
            accent=SKY,
        ))

        raters = pd.read_sql_query(
            "SELECT a.* FROM product_ratings p JOIN account_map a ON a.user_id = p.user_id"
            " WHERE p.parent_asin = ?",
            self.conn, params=[asin],
        )
        accounts_out = widgets.Output()
        with accounts_out:
            fig = accounts_figure(self.background, raters, "Where this product's raters sit among all accounts")
            display(fig)
            plt.close(fig)

        picks = db.safer_picks(self.conn, asin)
        pick_widgets = []
        for p in picks.itertuples():
            card = widgets.HTML(_card(
                f'<div style="font-size:14px; font-weight:600; min-height:40px;">{_esc(_short(p.title, 75))}</div>'
                f'<div style="margin:8px 0 2px;">{_pill(p.verdict)}</div>'
                f'<div style="font-size:13px; color:{MUTED}; margin-top:6px;">'
                f'{p.clean_mean:.1f} stars from {int(p.clean_n)} clean ratings · reliability {p.reliability:.0f}</div>',
                accent=COLOURS[p.verdict], extra="margin-bottom:4px;",
            ))
            btn = widgets.Button(description="Check this product", layout=widgets.Layout(width="100%"))
            btn.style.button_color = TINTS[p.verdict]
            btn.add_class("pick")
            btn.on_click(lambda _, a=p.parent_asin: self.check(a))
            pick_widgets.append(widgets.VBox([card, btn], layout=widgets.Layout(margin="0 0 10px")))
        if pick_widgets:
            picks_title = widgets.HTML(
                f'<div style="{FONT} font-size:17px; font-weight:650; color:{INK}; margin:8px 2px 2px;">'
                f'Safer similar picks</div><div style="{FONT} font-size:13px; color:{MUTED}; margin:0 2px 6px;">'
                f'Rated by the same people, Reliable, at least 5 clean ratings and 3.5 stars or more.</div>'
            )
            grid = widgets.GridBox(
                pick_widgets,
                layout=widgets.Layout(width="100%", grid_template_columns="repeat(auto-fill, minmax(240px, 1fr))",
                                      grid_gap="10px"),
            )
            picks_box = [picks_title, grid]
        else:
            picks_box = [widgets.HTML(f'<div style="{FONT} color:{MUTED};">No Reliable, well-rated similar'
                                      f' products were found for this one.</div>')]

        self.result.children = [verdict_card, charts, why_card, accounts_out, *picks_box]
        self._say(f"Showing {_esc(_short(r['title'], 60))}.")
        return r
