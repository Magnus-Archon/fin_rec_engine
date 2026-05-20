"""
Data Setup Script — Nigerian Financial Recommendation Engine
============================================================
Run this once before starting the API. Downloads and saves all datasets:

  1. Nigeria Banking Crisis History          (pydataset — bundled R dataset)
  2. US Macroeconomic Timeseries             (statsmodels — bundled dataset)
  3. US Finance Industry Profits             (pydataset — bundled R dataset)
  4. US Economics Timeseries                 (pydataset — bundled R dataset)
  5. Nigerian Financial Products Catalogue   (local JSON — curated from CBN/SEC/NGX)
  6. Nigerian Macro Context                  (live CBN/NBS figures hardcoded Q1 2025)

WHY THESE DATASETS?
-------------------
- pydataset and statsmodels ship data as Python package files — no external HTTP needed.
- Nigerian Banking Crisis data (1800–2010) provides real historical risk context for the
  macro adjuster: Nigeria had banking crises in 1992-1997; the model down-weights products
  that historically performed poorly in such regimes.
- US Macroeconomic timeseries (real interest rates, GDP, inflation) gives a long-run
  baseline for understanding what "high inflation" means and how asset classes respond.
- Nigerian Financial Products are curated from:
    * CBN circulars and monetary policy statements (MPR, T-bill rates)
    * DMO prospectuses (FGN Bonds, Eurobonds, Sukuk)
    * NGX market data (equity returns, REIT listings)
    * SEC Nigeria (registered funds, MF data)
    * PenCom AUM reports (pension fund data)
    * Company websites (PiggyVest, ARM, Stanbic IBTC)

IS IT NIGERIA-BASED?
--------------------
Yes. Every financial product is real and available in Nigeria:
- NGX-listed equities (Dangote Cement, GTCO, MTN Nigeria)
- CBN T-bills (sold via primary dealer banks weekly)
- FGN Savings Bond (DMO, min ₦5,000)
- Domiciliary accounts (GTBank, Zenith, Access)
- PiggyVest / Cowrywise (5M+ Nigerian users)
- UPDC REIT / SFS REIT (NGX-listed)
- Farmcrowdy / Thrive Agric (Nigerian agri-crowdfunding)
- LAPO MFB / ACCION MFB (CBN-licensed microfinance)

The macro adjuster uses real Nigeria CBN MPR (27.5%), NBS CPI (24.48%),
and NGN/USD rate (₦1,580) as of Q1 2025.

Usage:
    python scripts/setup_data.py
"""

import sys, json, logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger("fre.setup")

BASE_DIR = Path(__file__).parent.parent
DATA_RAW = BASE_DIR / "data" / "raw"
DATA_PRO = BASE_DIR / "data" / "processed"
DATA_FB  = BASE_DIR / "data" / "feedback"
MODEL_DIR = BASE_DIR / "models"

for d in [DATA_RAW, DATA_PRO, DATA_FB, MODEL_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def check_dependencies():
    missing = []
    for pkg in ["pydataset","statsmodels","pandas","numpy","sklearn","joblib","pyarrow","fastapi","uvicorn"]:
        try:
            __import__(pkg.replace("-","_"))
        except ImportError:
            missing.append(pkg)
    if missing:
        log.error(f"Missing packages: {missing}")
        log.error("Run: pip install " + " ".join(missing))
        sys.exit(1)
    log.info("✅ All dependencies present")


def download_nigeria_banking_crises():
    """Real historical banking crisis data for Nigeria (1800–2010)."""
    out = DATA_RAW / "nigeria_banking_crises.csv"
    if out.exists():
        log.info(f"  Already exists: {out.name}")
        return
    from pydataset import data
    import pandas as pd
    df = data("bankingCrises")
    ng = df[["year","Nigeria"]].rename(columns={"Nigeria":"banking_crisis"})
    ng.to_csv(out, index=False)
    crises = ng[ng["banking_crisis"]==1]["year"].tolist()
    log.info(f"  ✅ Nigeria banking crises saved — crisis years: {crises}")


def download_macro_timeseries():
    """US macroeconomic quarterly data (real interest rates, GDP, inflation) — long-run baseline."""
    out = DATA_RAW / "macro_timeseries.csv"
    if out.exists():
        log.info(f"  Already exists: {out.name}")
        return
    import statsmodels.api as sm
    df = sm.datasets.macrodata.load_pandas().data
    df.to_csv(out, index=False)
    log.info(f"  ✅ Macro timeseries saved — {len(df)} quarters | cols: {list(df.columns)}")


def download_finance_industry():
    """US Finance Industry Profits — structural benchmark for finance sector share of GDP."""
    out = DATA_RAW / "finance_industry_profits.csv"
    if out.exists():
        log.info(f"  Already exists: {out.name}")
        return
    from pydataset import data
    df = data("USFinanceIndustry")
    df.to_csv(out, index=False)
    log.info(f"  ✅ Finance Industry Profits saved — {len(df)} rows")


def download_economics_timeseries():
    """US Economics timeseries (savings rate, unemployment) — signals for product timing."""
    out = DATA_RAW / "us_economics_timeseries.csv"
    if out.exists():
        log.info(f"  Already exists: {out.name}")
        return
    from pydataset import data
    df = data("economics")
    df.to_csv(out, index=False)
    log.info(f"  ✅ US Economics timeseries saved — {len(df)} months")


def verify_products_catalogue():
    """Verify Nigerian financial products catalogue is present and valid."""
    out = DATA_RAW / "nigerian_financial_products.json"
    if not out.exists():
        log.error(f"  ❌ Missing: {out}")
        log.error("  The products catalogue should be included with the project.")
        sys.exit(1)
    products = json.loads(out.read_text())
    log.info(f"  ✅ Nigerian financial products: {len(products)} products")
    cats = set(p["category"] for p in products)
    currencies = set(p["currency"] for p in products)
    log.info(f"     Categories: {sorted(cats)}")
    log.info(f"     Currencies: {currencies}")
    log.info(f"     Products: {[p['name'] for p in products[:5]]}…")


def print_nigeria_context():
    """Print the Nigerian market context used by the engine."""
    log.info("")
    log.info("📊 Nigerian Macro Context (Q1 2025 — embedded in engine):")
    log.info("   CBN MPR:         27.5%  (Monetary Policy Rate)")
    log.info("   CPI Inflation:   24.48% (NBS Feb 2025)")
    log.info("   NGN/USD Rate:    ₦1,580 (NAFEM Feb 2025)")
    log.info("   NGX ASI YTD:     +4.0%  (2024 full year)")
    log.info("   GDP Growth:      3.84%  (Q3 2024 real)")
    log.info("   Macro Regime:    HIGH INFLATION")
    log.info("")
    log.info("🇳🇬 Nigerian Products Covered:")
    log.info("   Fixed Income: CBN T-bills, FGN Savings Bond, FGN Eurobond, Sukuk/Green Bond, Commercial Paper")
    log.info("   Equity:       NGX Blue Chips (Dangote, GTCO, MTN), NGX Small/Mid Cap")
    log.info("   Funds:        ARM MMF, Stanbic IBTC Balanced, Eurobond ETF")
    log.info("   Savings:      Domiciliary (USD), PiggyVest/Cowrywise, Microfinance/Cooperative")
    log.info("   Real Estate:  UPDC REIT, SFS REIT")
    log.info("   Alternative:  Farmcrowdy/Thrive Agric, Startup Equity (VC), Stablecoin/DeFi")
    log.info("   Retirement:   PenCom RSA Fund (CPS — contributory pension)")
    log.info("   Credit:       SME Working Capital Loans (banks, MFBs, Carbon, FairMoney)")
    log.info("   Diaspora:     FGN Diaspora Bond, Remittance investment")


def run_training():
    """Run the full training pipeline after data is in place."""
    log.info("")
    log.info("🤖 Running training pipeline…")
    sys.path.insert(0, str(BASE_DIR))
    from scripts.train import train
    metadata = train()
    log.info(f"  ✅ Training complete — model version {metadata['version']}")
    log.info(f"     Regime:     {metadata['macro_regime']}")
    log.info(f"     Products:   {metadata['n_products']}")
    log.info(f"     Features:   {len(metadata['feature_names'])}")


def main():
    log.info("=" * 60)
    log.info("  Nigerian Financial Recommendation Engine — Data Setup")
    log.info("=" * 60)
    log.info("")

    log.info("1. Checking dependencies…")
    check_dependencies()

    log.info("")
    log.info("2. Downloading / verifying datasets…")
    download_nigeria_banking_crises()
    download_macro_timeseries()
    download_finance_industry()
    download_economics_timeseries()
    verify_products_catalogue()

    print_nigeria_context()

    log.info("3. Running training pipeline…")
    run_training()

    log.info("")
    log.info("=" * 60)
    log.info("✅ Setup complete. Start the API with:")
    log.info("   uvicorn api.main:app --reload --port 8001")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
