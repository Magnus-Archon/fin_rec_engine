# 🇳🇬 Nigerian Financial Recommendation Engine

> **Multimodel hybrid recommendation system for Nigerian financial products.**
> Content-based filtering + real CBN/NBS macro signals + collaborative filter feedback loop.
> NLP query interface, portfolio allocator, and full REST API via FastAPI.

---

## Quick Start

```bash
# 1. Install dependencies
pip install fastapi uvicorn pandas numpy scikit-learn joblib pyarrow \
            statsmodels pydataset pydantic sentence-transformers

# 2. Download datasets and train models
python scripts/setup_data.py

# 3. Start API
uvicorn api.main:app --reload --port 8001

# 4. Open docs
open http://localhost:8001/docs

# 5. Run unseen-data tests
python scripts/test_unseen.py
```

---

## Is It Nigeria-Based?

**Yes, 100%.** Every product is real and available in Nigeria right now:

| Category | Products |
|----------|----------|
| **Fixed Income** | CBN T-bills (91-day), FGN Savings Bond, FGN Eurobond, Sukuk/Green Bond, Corporate Paper (FMDQ) |
| **Equity** | NGX Blue Chips (Dangote, GTCO, MTN Nigeria, BUA), NGX Small/Mid Cap |
| **Funds** | ARM Money Market Fund, Stanbic IBTC Balanced Fund, Eurobond ETF (ARM/Meristem) |
| **Savings** | Domiciliary USD Account (GTBank/Zenith/Access), PiggyVest/Cowrywise, LAPO/ACCION MFB |
| **Real Estate** | UPDC REIT, SFS REIT (both NGX-listed) |
| **Alternative** | Farmcrowdy/Thrive Agric, Startup Equity (VC), USDT/Stablecoin DeFi |
| **Retirement** | PenCom CPS/RSA Fund (mandatory for formal sector) |
| **Credit** | SME Working Capital (GTBank, Access, Carbon, FairMoney) |
| **Diaspora** | FGN Diaspora Bond, Remittance investment products |

---

## Architecture

```
User Profile / NLP Query
        │
        ▼
┌─────────────────────────────────────────────────┐
│          Hybrid Recommendation Engine           │
│                                                 │
│  ┌──────────────┐  ┌──────────────┐  ┌───────┐ │
│  │ Content-Based│  │Macro Context │  │Collab │ │
│  │   Model 55%  │  │  Model 25%   │  │  20%  │ │
│  │              │  │              │  │(SVD)  │ │
│  │Rule-enhanced │  │Real CBN/NBS  │  │Grows  │ │
│  │cosine sim on │  │signals:      │  │from   │ │
│  │product feats │  │MPR 27.5%     │  │user   │ │
│  │              │  │CPI 24.48%    │  │feedback│ │
│  │              │  │FX ₦1,580/USD │  │       │ │
│  └──────────────┘  └──────────────┘  └───────┘ │
│                                                 │
│         Blended Score → Ranked Products         │
└─────────────────────────────────────────────────┘
        │
        ▼
  Recommendations + Explanations + Similar Products
        │
        ▼
  Feedback Loop (SQLite) → Retrain Collab Filter
```

---

## Datasets Used

| Dataset | Source | What it powers |
|---------|--------|----------------|
| Nigerian Banking Crisis History (1800–2010) | `pydataset` (bundled R dataset) | Macro risk regime detection; historical crisis years 1992–1997 |
| US Macroeconomic Timeseries (203 quarters) | `statsmodels.datasets.macrodata` | Long-run real interest rate baseline; inflation regime benchmark |
| US Finance Industry Profits (84 years) | `pydataset` | Finance sector structural benchmarks |
| US Economics Timeseries (478 months) | `pydataset` | Savings rate and unemployment signals |
| Nigerian Financial Products (20 products) | Curated from CBN/SEC/NGX/DMO/PenCom | The recommendation target catalogue |
| User Feedback (SQLite) | Runtime | Grows collaborative filter over time |

**Note:** `pydataset` and `statsmodels` ship data as Python package files — no external HTTP required. `setup_data.py` downloads them automatically via pip.

---

## Macro Context (Q1 2025 — Embedded)

| Indicator | Value | Source |
|-----------|-------|--------|
| CBN MPR | 27.5% | CBN MPC Statement Nov 2024 |
| CPI Inflation | 24.48% | NBS Consumer Price Report Feb 2025 |
| NGN/USD (NAFEM) | ₦1,580 | CBN/FMDQ Feb 2025 |
| NGX ASI 2024 | +4.0% | NGX Group Market Report |
| Real GDP Growth | 3.84% | NBS GDP Report Q3 2024 |
| Nigeria Banking Crises | 1992, 1993, 1994, 1995, 1997 | pydataset `bankingCrises` |
| Macro Regime | **HIGH INFLATION** | Derived: CPI > 20% threshold |

**Implication:** In high-inflation regime, the engine boosts USD-denominated instruments and short-tenor NGN products (T-bills, MMF), and down-weights long-tenor NGN fixed instruments.

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | System health + macro regime |
| `GET` | `/macro` | Full Nigerian macro context |
| `GET` | `/products` | Browse 20 Nigerian financial products |
| `GET` | `/products/{id}` | Product detail + similar products |
| `POST` | `/recommend` | Full profile → top N recommendations |
| `POST` | `/recommend/quick` | Minimal onboarding (3 fields) |
| `POST` | `/recommend/nlp` | Free-text query → recommendations |
| `POST` | `/portfolio/allocate` | Total amount → portfolio allocation |
| `POST` | `/feedback` | Log interaction (view/click/save/apply/reject) |
| `POST` | `/feedback/rate` | Explicit 1–5 star rating |
| `GET` | `/feedback/history/{user_id}` | User interaction history |
| `GET` | `/analytics` | Platform analytics |
| `POST` | `/admin/retrain` | Retrain collaborative filter from feedback |

---

## Example: NLP Query

```bash
curl -X POST http://localhost:8001/recommend/nlp \
  -H "Content-Type: application/json" \
  -d '{"query": "I am a market woman in Lagos, I want to save for my children school fees, low risk"}'
```

Response includes: CBN T-bills (22.5% p.a.), FGN Savings Bond (18.5% p.a.), PiggyVest/Cowrywise (13% p.a.) — all regulated, all accessible from ₦1,000.

---

## Test Results (Unseen Profiles)

```
✅  Profile Recommendations  — 6 unseen Nigerian personas all correctly matched
✅  NLP Query Parsing         — 4 unseen Nigerian language queries all correctly parsed  
✅  Portfolio Allocation      — 3 unseen amounts correctly allocated (100% sum, right return)
✅  Feedback Loop             — SQLite interactions + profile persistence verified
✅  Macro Context             — Real CBN/NBS data validated (MPR 27.5%, crisis years 1992-97)

5/5 test suites passed
```

---

## File Structure

```
fin_rec_engine/
├── scripts/
│   ├── setup_data.py              ← Run first: downloads data + trains models
│   ├── train.py                   ← Training pipeline
│   └── test_unseen.py             ← Full unseen-data test suite
├── api/
│   ├── main.py                    ← FastAPI application (all routes)
│   ├── engine.py                  ← Hybrid recommendation engine
│   ├── schemas.py                 ← Pydantic v2 request/response schemas
│   └── train.py                   ← Training functions (shared with scripts/)
├── data/
│   ├── raw/
│   │   ├── nigerian_financial_products.json   ← 20 real Nigerian products
│   │   ├── nigeria_banking_crises.csv         ← Real crisis history (pydataset)
│   │   ├── macro_timeseries.csv               ← Real quarterly macro (statsmodels)
│   │   ├── finance_industry_profits.csv       ← Real finance sector data
│   │   └── us_economics_timeseries.csv        ← Real savings/unemployment data
│   ├── processed/
│   │   └── products.parquet                   ← Feature-engineered product matrix
│   └── feedback/
│       └── interactions.db                    ← SQLite feedback store
├── models/
│   ├── product_features.pkl                   ← 20×18 feature matrix
│   ├── product_similarity.pkl                 ← 20×20 cosine similarity matrix
│   ├── macro_adjustments.pkl                  ← Per-product macro scores
│   ├── feature_scaler.pkl                     ← MinMaxScaler
│   └── metadata.json                          ← Model version + data sources
└── ui/
    └── App.jsx                                ← React dashboard (FastAPI backend)
```
