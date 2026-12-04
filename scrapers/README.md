# Scrapers

The four notebooks that collected this project's raw data in July–August 2026, one per source. Open them in Jupyter and run the cells in order; each writes timestamped Excel files (Med24 also writes CSV checkpoints).

| Notebook | Source | How it works |
|---|---|---|
| `med24.ipynb` | med24.uz, a price aggregator covering hundreds of clinics | Reads the site's JSON API with `requests`. It loads the region list from the API, pages through every clinic, then walks each clinic's service tree in a 6-thread pool. It retries with backoff, waits out connection drops, saves CSV checkpoints and makes a final pass over clinics that returned nothing. |
| `mtm.ipynb` | mtm.uz price list | Selenium (undetected-chromedriver) opens each price page; BeautifulSoup reads the table rows. |
| `bmtm.ipynb` | bmtm.uz price list | Selenium expands every collapsed category, then BeautifulSoup picks out each service and its price. |
| `vitros.ipynb` | vitros.uz lab tests | Selenium opens each test category and scrolls until every card has loaded; BeautifulSoup reads the name, code, biomaterial and price. |

## Run

```bash
pip install -r scrapers/requirements.txt
```

The Selenium notebooks need Google Chrome. The pipeline looks for the exact file names from the 2026 runs (`src/config.py` and `setup_data.py` list them), so update those names to use a new scrape; `setup_data.py` then copies the files into `data/raw/`.

The saved notebook outputs were cleared before publishing because they held scraped data. These scrapers read publicly listed prices: check each site's terms before running them again, and keep the pauses between requests.
