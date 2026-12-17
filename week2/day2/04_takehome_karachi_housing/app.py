"""Streamlit UI for the Karachi Housing Finder.

Run from the project root:
    streamlit run week2/day2/04_takehome_karachi_housing/app.py

All cleaning, SQL and matching lives in housing_service.py. This file only handles layout and charts.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from matplotlib.figure import Figure

from housing_service import (
    add_price_per_sqft,
    find_similar_homes,
    query_all_listings,
    query_area_summary,
    query_empty_areas,
    run_housing_etl,
)

BASE_DIR = Path(__file__).parent
RAW_DIR = BASE_DIR / "data" / "raw"
DB_PATH = BASE_DIR / "data" / "cleaned" / "karachi_housing.db"

ALL_AREAS = "All neighborhoods"
BAR_COLOR = "#257de0"

# Fixed color and marker per neighborhood. The colors stay distinguishable with color blindness,
# and the marker shapes mean the chart never depends on color alone.
AREA_COLORS = {
    "Clifton": "#257de0",
    "DHA Phase 6": "#f47230",
    "Gulshan-e-Iqbal": "#00b894",
    "North Nazimabad": "#8a4b08",
    "PECHS": "#7a1fa2",
    "Bahria Town": "#666666",
}
AREA_MARKERS = {
    "Clifton": "o",
    "DHA Phase 6": "s",
    "Gulshan-e-Iqbal": "D",
    "North Nazimabad": "^",
    "PECHS": "P",
    "Bahria Town": "X",
}

COLUMN_CONFIG = {
    "match_pct": st.column_config.ProgressColumn("Match", format="%.1f%%", min_value=0, max_value=100),
    "listing_id": "ID",
    "title": "Title",
    "area_id": "Area ID",
    "area_raw": "Neighborhood (raw)",
    "area_name": "Neighborhood",
    "zone": "Zone",
    "bedrooms": "Beds",
    "baths": "Baths",
    "sqft": st.column_config.NumberColumn("Sq Ft", format="localized"),
    "price_crore": st.column_config.NumberColumn("Price (Cr)", format="%.1f"),
    "price_per_sqft": st.column_config.NumberColumn("PKR per Sq Ft", format="localized"),
    "year_built": st.column_config.NumberColumn("Built", format="%d"),
    "listing_count": "Listings",
    "avg_price_crore": st.column_config.NumberColumn("Avg Price (Cr)", format="%.2f"),
    "avg_sqft": st.column_config.NumberColumn("Avg Sq Ft", format="localized"),
}
MATCH_COLUMNS = [
    "match_pct",
    "title",
    "area_name",
    "bedrooms",
    "baths",
    "sqft",
    "price_crore",
    "price_per_sqft",
    "year_built",
    "listing_id",
]
# The columns that cleaning changes come first, so raw and clean can be compared side by side
AUDIT_COLUMNS = ["listing_id", "area_raw", "area_name", "price_crore", "year_built", "bedrooms", "sqft", "title"]


def show_table(df: pd.DataFrame, columns: list[str] | None = None) -> None:
    st.dataframe(df, width="stretch", hide_index=True, column_order=columns, column_config=COLUMN_CONFIG)


def show_chart(fig: Figure, how_to_read: str) -> None:
    """Draw a chart with its plain-English explanation right below it."""
    st.pyplot(fig)
    plt.close(fig)
    st.info(f"**How to read:** {how_to_read}")


def median_prices(listings_df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Median price and number of homes for each value of `group_col`."""
    return listings_df.groupby(group_col, as_index=False).agg(
        median_price=("price_crore", "median"),
        homes=("listing_id", "count"),
    )


def plot_median_bars(medians: pd.DataFrame, labels: pd.Series, title: str, xlabel: str) -> Figure:
    """Bar chart of median prices, with the y-axis starting at 0 and the value above each bar."""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    tick_labels = labels + "\n(" + medians["homes"].astype(str) + " homes)"
    sns.barplot(x=tick_labels, y=medians["median_price"], color=BAR_COLOR, saturation=1, width=0.55, ax=ax)
    white_box = {"facecolor": "white", "edgecolor": "none", "pad": 1}  # keeps gridlines off the numbers
    ax.bar_label(ax.containers[0], fmt="%.2f", padding=4, bbox=white_box)
    ax.set_ylim(0, medians["median_price"].max() * 1.15)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Median price (PKR Crore)")
    ax.tick_params(axis="x", labelsize=9)
    sns.despine(ax=ax, left=True)
    fig.tight_layout()
    return fig


def plot_size_vs_price(listings_df: pd.DataFrame) -> Figure:
    """Scatter plot with one point per home, colored by neighborhood."""
    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.scatterplot(
        data=listings_df.sort_values("area_name"),
        x="sqft",
        y="price_crore",
        hue="area_name",
        style="area_name",
        palette=AREA_COLORS,
        markers=AREA_MARKERS,
        s=110,
        ax=ax,
    )
    ax.set_ylim(0, listings_df["price_crore"].max() * 1.1)
    ax.xaxis.set_major_formatter("{x:,.0f}")
    ax.set_title("Home size vs price", loc="left", fontweight="bold")
    ax.set_xlabel("Area (Sq Ft)")
    ax.set_ylabel("Price (PKR Crore)")
    ax.legend(title="Neighborhood", loc="upper left")
    sns.despine(ax=ax, left=True)
    fig.tight_layout()
    return fig


def show_matcher(listings_df: pd.DataFrame) -> None:
    st.subheader("Pick your ideal home")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        bedrooms = st.radio("Bedrooms", options=[2, 3, 4, 5], index=1, horizontal=True)
    with c2:
        sqft = st.slider("Area (Sq Ft)", min_value=900, max_value=4500, value=1800, step=100)
    with c3:
        budget = st.slider("Budget (PKR Crore)", min_value=1.0, max_value=12.0, value=3.8, step=0.2)
    with c4:
        area_options = [ALL_AREAS] + sorted(listings_df["area_name"].unique())
        selected_area = st.selectbox("Neighborhood (optional)", area_options)

    # Score every home first and filter afterwards. Filtering first would change the min-max
    # range, so the same home would get a different match % depending on the filter.
    matches = find_similar_homes(listings_df, bedrooms, sqft, budget, top_n=len(listings_df))
    if selected_area != ALL_AREAS:
        matches = matches[matches["area_name"] == selected_area]

    show_table(matches.head(5), columns=MATCH_COLUMNS)
    st.caption(
        "Match compares bedrooms, size and price equally. 100% means all three are exactly what you asked for. "
        "Budget is a target, not a limit, so some matches can cost more."
    )


def show_neighborhoods() -> None:
    st.subheader("Neighborhoods with listings")
    min_listings = st.slider("Minimum number of listings", min_value=1, max_value=6, value=1)
    summary = query_area_summary(DB_PATH, min_listings=min_listings)
    if summary.empty:
        st.info(f"No neighborhood has {min_listings} or more listings.")
    else:
        show_table(summary)

    st.subheader("Neighborhoods with zero listings")
    show_table(query_empty_areas(DB_PATH))


def show_charts(listings_df: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid", rc={"grid.color": "#e6e6e6"})
    left, right = st.columns(2)

    with left:
        by_area = median_prices(listings_df, "area_name").sort_values("median_price", ascending=False)
        priciest, cheapest = by_area.iloc[0], by_area.iloc[-1]
        show_chart(
            plot_median_bars(by_area, by_area["area_name"], "Median price by neighborhood", "Neighborhood"),
            "Each bar is the middle price in that neighborhood: half the homes cost more, half cost less. "
            f"Taller means pricier. {priciest['area_name']} is the most expensive at "
            f"{priciest['median_price']:.2f} Cr and {cheapest['area_name']} is the cheapest at "
            f"{cheapest['median_price']:.2f} Cr.",
        )

    with right:
        by_beds = median_prices(listings_df, "bedrooms")
        fewest = by_beds.loc[by_beds["homes"].idxmin()]
        show_chart(
            plot_median_bars(
                by_beds, by_beds["bedrooms"].astype(str) + " Bed", "Median price by bedrooms", "Bedrooms"
            ),
            "Each bar is the middle price for homes with that many bedrooms. Taller means pricier. "
            f"The {fewest['bedrooms']:.0f} Bed bar comes from only {fewest['homes']:.0f} homes, "
            "so treat it as a rough guide.",
        )

    show_chart(
        plot_size_vs_price(listings_df),
        "Every point is one home. Further right is bigger, higher up is pricier. "
        "When two points sit above the same size, the higher one costs more for the same space.",
    )


def show_audit(areas_raw_df: pd.DataFrame, listings_raw_df: pd.DataFrame, listings_df: pd.DataFrame) -> None:
    st.subheader("What the cleaning changed")
    if st.button("Re-run the cleaning pipeline"):
        _, new_report = run_housing_etl(areas_raw_df, listings_raw_df, DB_PATH)
        st.session_state["housing_report"] = new_report
        st.success(f"Pipeline finished with {new_report['clean_listings']} clean homes.")

    raw_col, clean_col = st.columns(2)
    with raw_col:
        st.markdown(f"**Raw listings** ({len(listings_raw_df)} rows)")
        show_table(listings_raw_df, columns=AUDIT_COLUMNS)
    with clean_col:
        st.markdown(f"**Clean listings** ({len(listings_df)} rows)")
        show_table(listings_df, columns=AUDIT_COLUMNS)

    st.markdown("**Quality report** (`data/cleaned/quality_report.json`)")
    st.json(st.session_state["housing_report"])


st.set_page_config(page_title="Karachi Housing Finder", page_icon="🏠", layout="wide")
st.title("Karachi Housing Finder")
st.caption("Find the homes closest to what you want, and compare prices across Karachi neighborhoods.")

areas_raw_df = pd.read_csv(RAW_DIR / "areas.csv")
listings_raw_df = pd.read_csv(RAW_DIR / "listings_raw.csv")

# Clean the data once per browser session, not on every slider move
if "housing_report" not in st.session_state or not DB_PATH.exists():
    _, st.session_state["housing_report"] = run_housing_etl(areas_raw_df, listings_raw_df, DB_PATH)
report = st.session_state["housing_report"]
listings_df = add_price_per_sqft(query_all_listings(DB_PATH))

m1, m2, m3, m4 = st.columns(4)
m1.metric("Raw listings", report["raw_listings"])
m2.metric("Duplicates removed", report["duplicates_removed"])
m3.metric("Bad prices dropped", report["negative_prices_dropped"] + report["outlier_prices_dropped"])
m4.metric("Clean homes", report["clean_listings"])

matcher_tab, areas_tab, charts_tab, audit_tab = st.tabs(
    ["Find a home", "Neighborhoods", "Price charts", "Raw vs clean data"]
)
with matcher_tab:
    show_matcher(listings_df)
with areas_tab:
    show_neighborhoods()
with charts_tab:
    show_charts(listings_df)
with audit_tab:
    show_audit(areas_raw_df, listings_raw_df, listings_df)
