# Karachi Housing Finder

A small data app that turns messy Karachi property listings into a clean SQLite database,
then helps a homebuyer find the closest matching homes and compare neighborhood prices.

**Python · pandas · NumPy · SQLite · Streamlit · seaborn · pytest**

![Pick bedrooms, size and budget to see the closest matching homes](docs/find-a-home.png)

## The problem

A property portal has 23 raw listings that cannot be trusted as they are:

| Problem in the raw data | What the pipeline does |
|---|---|
| Neighborhoods spelled many ways (`" dha phase 6 "`, `DHA-6`, `gulshan`) | Trims, lowercases and maps each one to its official name |
| Listing `H101` appears twice | Keeps one copy |
| A negative price (-2.5 Cr) | Drops it |
| A typo price (999 Cr) | Drops it with the IQR rule: anything above Q3 + 1.5 × IQR (11.15 Cr here) |
| 4 homes with no `year_built` | **Keeps them.** The year is optional, and dropping them would lose 20% of the good data |

The result is **20 clean homes**, plus a
[quality report](week2/day2/04_takehome_karachi_housing/data/cleaned/quality_report.json)
that counts every row removed and why. The files in `data/raw/` are never changed.

## What the app does

- **Find a home:** pick bedrooms, sq ft and budget (PKR Crore) to get the 5 closest homes, each with a match %
  and its price per sq ft.
- **Neighborhoods:** average price and size per neighborhood, and which neighborhoods have zero listings (Bahria Town).
- **Price charts:** three charts, each with a plain-English "How to read" note.
- **Raw vs clean data:** the data before and after cleaning, side by side.

![Median price by neighborhood and bedrooms, and size against price](docs/price-charts.png)

## Run it

Requires Python 3.11+ (developed on 3.13).

```bash
git clone https://github.com/AbdulMateen015/Karachi-Housing-Finder.git
cd Karachi-Housing-Finder
python -m venv .venv
```

Activate the virtual environment:

| Shell | Command |
|---|---|
| Windows PowerShell | `.venv\Scripts\Activate.ps1` |
| Windows Git Bash | `source .venv/Scripts/activate` |
| macOS / Linux | `source .venv/bin/activate` |

Install the packages and start the app from the project root:

```bash
pip install -r requirements.txt
streamlit run week2/day2/04_takehome_karachi_housing/app.py
```

The app opens at <http://localhost:8501> and builds the database on first load.

## Tests

```bash
pytest -v week2/day2/04_takehome_karachi_housing/tests/test_housing.py
```

Expected result: **3 passed**. They cover the cleaning (including running it twice), the SQL queries and the matcher.

## Project structure

```
docs/                               screenshots
requirements.txt
week2/day2/04_takehome_karachi_housing/
  housing_service.py                cleaning, SQL queries and matching (no UI code)
  app.py                            Streamlit layout and charts
  data/raw/                         original CSV files, never modified
  data/cleaned/                     quality_report.json and the generated SQLite database
  tests/test_housing.py             pytest suite
  README.md                         the original exercise brief
```

## How the matching works

1. Bedrooms, sq ft and price are each scaled to 0–1. Otherwise sq ft (in the thousands) would decide every match and
   bedrooms (2 to 5) would hardly count.
2. The buyer's target is scaled with the same minimum and range as the homes.
3. The Euclidean distance between the target and each home becomes a match %: 100% is an exact match, and 0% is the
   furthest apart two homes can be.

**Why not cosine similarity?** It only compares proportions. A 2-bed, 1,000 sq ft, 1.5 Cr flat and a 4-bed, 2,000 sq ft,
3.0 Cr house would score as identical, because one is exactly double the other.

## Design decisions

- **Unknown neighborhoods stop the pipeline.** A spelling missing from the map would get no `area_id` and then silently
  disappear from the `INNER JOIN`. The pipeline raises an error naming the spelling instead.
- **Negative prices are removed before the IQR limit is calculated**, so they cannot distort it.
- **Match % does not depend on the filter.** Every home is scored first and the neighborhood filter applies afterwards.
  Filtering first would change the scaling range, so the same home would show a different score.
- **Charts avoid misleading the reader.** Bars start at 0, show medians rather than averages, and state how many homes
  they cover (the 5 Bed bar is based on only 2).
- **SQL values are passed as `?` parameters**, and every connection is closed after use.

## Limitations

There are only 20 homes, 4 per neighborhood, so the medians show how the app works and are not real market prices.

## Credits

Built for the NED AI Bootcamp (Week 2 take-home). The bootcamp provided the raw data, the tests and the
[starter code](https://github.com/ZafarAli110/ned-ai-bootcamp/tree/main/week2/day2/04_takehome_karachi_housing).
