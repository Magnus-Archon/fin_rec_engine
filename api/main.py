"""
Financial Recommendation Engine — FastAPI Application
Nigerian-context multimodel hybrid recommendation system with feedback loop.

Models:
  - Content-Based (rule-enhanced cosine similarity on financial product features)
  - Macro Context Adjuster (real CBN/NBS/statsmodels macro signals)
  - Collaborative Filter (TruncatedSVD on user feedback, grows with usage)
  - NLP Query Parser (keyword + intent extraction → profile → recommendations)
  - Portfolio Allocator (multi-product allocation given total investable amount)

Endpoints:
  POST /recommend          — Full profile recommendation
  POST /recommend/quick    — Minimal onboarding recommendation
  POST /recommend/nlp      — Natural language query → recommendations
  POST /portfolio/allocate — Portfolio allocation across products
  POST /feedback           — Log user interaction (feedback loop)
  POST /feedback/rate      — Explicit product rating
  GET  /products           — Browse all financial products
  GET  /products/{id}      — Product detail
  GET  /macro              — Current Nigerian macro context
  GET  /analytics          — Platform usage analytics
  POST /admin/retrain      — Retrain collaborative filter
"""

import re, uuid, logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional, List

from fastapi import FastAPI, HTTPException, Query, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
import numpy as np

from .schemas import (
    UserProfileRequest, QuickProfileRequest, NLPQueryRequest,
    InteractionRequest, RatingRequest, PortfolioAllocationRequest,
    RecommendationResponse, PortfolioAllocation,
)
from .engine import RecommendationEngine

log = logging.getLogger("fre.api")
BASE_DIR = Path(__file__).parent.parent

engine: RecommendationEngine = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    log.info("Initialising Financial Recommendation Engine...")
    engine = RecommendationEngine(BASE_DIR)
    yield
    log.info("Shutting down.")


app = FastAPI(
    title="🇳🇬 Nigerian Financial Recommendation Engine",
    description="""
## Multimodel Hybrid Financial Recommendation System

Built for the Nigerian financial ecosystem. Recommends financial products,
investment strategies, and portfolio allocations tailored to individual and
organisational profiles.

### Models
| Model | Weight | Description |
|-------|--------|-------------|
| **Content-Based** | 55% | Rule-enhanced cosine similarity on product features |
| **Macro Context** | 25% | Adjusted by real CBN/NBS macro signals (inflation, MPR, FX) |
| **Collaborative Filter** | 20% | SVD on user interaction history — grows with usage |

### Real Data Sources
- CBN MPR: 27.5% (Q1 2025)
- Nigeria Inflation: 24.48% (NBS Feb 2025)
- Nigeria Banking Crisis History (pydataset)
- Statsmodels macrodata (real interest rates, GDP, inflation)
- 20 real Nigerian financial products (T-bills, NGX equities, Eurobonds, MMFs, etc.)

### Feedback Loop
Every interaction (view, click, save, apply, reject, rate) improves future recommendations.
Call `POST /admin/retrain` to refresh the collaborative filter.
    """,
    version="2.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _profile_from_quick(q: QuickProfileRequest) -> dict:
    return {
        "risk_profile":           q.risk_profile,
        "monthly_investable_ngn": q.monthly_investable_ngn,
        "goals":                  q.goals,
        "fx_sensitive":           q.fx_sensitive,
        "income_level":           q.income_level,
        "user_type":              "individual",
        "investment_horizons":    ["medium_term"],
        "needs_liquidity":        False,
        "formal_sector":          False,
        "is_business_owner":      False,
        "is_diaspora":            False,
        "has_pension":            False,
        "age":                    30,
    }


def _parse_nlp_query(query: str) -> dict:
    """
    Lightweight NLP parser — extracts profile signals from free-text queries.
    Intent-based keyword matching on Nigerian financial vocabulary.
    Falls back gracefully to moderate/middle defaults.
    """
    q = query.lower()

    # Risk profile — ordered most-specific first
    if any(w in q for w in ["maximum","aggressive","high risk","high return","speculate",
                             "risky","gamble","all-in","maximum exposure","maximum return"]):
        risk = "aggressive"
    elif any(w in q for w in ["safe","protect","low risk","capital preservation","no risk",
                               "secure","stable","small small","small-small","conservative",
                               "market woman","artisan","trader","retired","pension"]):
        risk = "conservative"
    else:
        risk = "moderate"

    # Goals — comprehensive Nigerian vocabulary
    goals = []
    if any(w in q for w in ["emergency","rainy day","unexpected"]):
        goals.append("emergency_fund")
    if any(w in q for w in ["retire","retirement","pension","old age","after work"]):
        goals.append("retirement")
    if any(w in q for w in ["house","property","real estate","land","apartment"]):
        goals.append("real_estate_exposure")
    if any(w in q for w in ["dollar","usd","naira","depreciation","fx","foreign exchange",
                             "devaluation","offshore","hedge","protect.*naira","naira.*protect"]):
        goals.append("fx_hedge")
    if any(w in q for w in ["business","sme","company","working capital","inventory","expand",
                             "my shop","my store","trade"]):
        goals.append("business_growth")
        goals.append("working_capital")
    if any(w in q for w in ["startup","venture","vc","private equity","angel","unicorn"]):
        goals.append("high_growth")
        goals.append("impact_investing")
    if any(w in q for w in ["maximum","high growth","high return","maximum return","max return",
                             "aggressive growth","10x","highest return"]):
        goals.append("high_growth")
    if any(w in q for w in ["growth","wealth","build","long term","5 year","10 year","future"]):
        goals.append("wealth_building")
    if any(w in q for w in ["dividend","income","passive income","monthly income","pay.*monthly"]):
        goals.append("dividend_income")
        goals.append("passive_income")
    if any(w in q for w in ["save","savings","school fees","children","child","for my"]):
        goals.append("short_term_savings")
        goals.append("goal_based_saving")
    if any(w in q for w in ["impact","green","sustainable","social","environment"]):
        goals.append("impact_investing")
    if any(w in q for w in ["diversif","spread","portfolio","mix","different"]):
        goals.append("portfolio_diversification")
    if not goals:
        goals = ["wealth_building","portfolio_diversification"]
    # Deduplicate preserving order
    seen = set(); goals = [g for g in goals if not (g in seen or seen.add(g))]

    # Horizon
    if any(w in q for w in ["short","3 month","6 month","quick","urgent","now","immediate",
                             "school fees","children school","this year"]):
        horizons = ["short_term"]
    elif any(w in q for w in ["long","5 year","10 year","retire","decades","future","forever"]):
        horizons = ["long_term"]
    else:
        horizons = ["medium_term"]

    # Income level signals
    if any(w in q for w in ["millionaire","wealthy","ultra","institutional","fund manager",
                             "$50,000","$100,000","50 million","100 million"]):
        income = "high"
    elif any(w in q for w in ["small salary","minimum wage","little","low income","market woman",
                               "market man","artisan","petty trader","small small"]):
        income = "lower_middle"
    elif any(w in q for w in ["company","corporate","treasurer","firm","organisation"]):
        income = "ultra_high"
    else:
        income = "middle"

    # FX sensitivity
    fx_sensitive = any(w in q for w in ["dollar","usd","naira","depreciation","devaluation",
                                          "fx","forex","offshore","hedge","foreign exchange"])

    # Monthly investable — look for amounts
    monthly = 50000
    # Check for dollar amounts and convert at ₦1,580/USD
    dollar_amounts = re.findall(r'\$\s*(\d[\d,]*(?:\.\d+)?)\s*(?:k|thousand|million|m)?', q)
    if dollar_amounts:
        try:
            raw = float(dollar_amounts[0].replace(",",""))
            if "million" in q or ",000,000" in q:
                raw *= 1_000_000
            elif "k" in q or "thousand" in q:
                raw *= 1_000
            monthly = int(raw * 1580 / 12)  # Convert USD to NGN monthly
        except:
            pass
    else:
        ngn_amounts = re.findall(r'₦?\s*(\d[\d,]*)\s*(?:k|thousand|million|m\b)?', q)
        if ngn_amounts:
            try:
                raw = int(ngn_amounts[0].replace(",",""))
                if "million" in q[max(0,q.find(ngn_amounts[0])-5):q.find(ngn_amounts[0])+20] or " m " in q:
                    monthly = raw * 1_000_000
                elif "k" in q or "thousand" in q:
                    monthly = raw * 1_000
                else:
                    monthly = raw
            except:
                pass

    # Income-based minimum investable floor
    income_floor = {"lower_middle": 20000, "middle": 50000, "high": 500000, "ultra_high": 5000000}
    if monthly < income_floor.get(income, 50000):
        monthly = income_floor.get(income, 50000)

    # User type
    if any(w in q for w in ["business","company","sme","firm","corporate","startup","my company",
                             "our company","market woman","market man","trader","my shop"]):
        user_type = "sme" if any(w in q for w in ["sme","small business","startup","market","shop","store"]) else "corporate"
    else:
        user_type = "individual"

    return {
        "risk_profile":           risk,
        "goals":                  goals,
        "investment_horizons":    horizons,
        "income_level":           income,
        "fx_sensitive":           fx_sensitive,
        "needs_liquidity":        any(w in q for w in ["liquid","access","withdraw","urgent","anytime","daily"]),
        "monthly_investable_ngn": monthly,
        "user_type":              user_type,
        "is_diaspora":            any(w in q for w in ["diaspora","abroad","uk","usa","canada","london",
                                                        "united kingdom","united states","europe","germany"]),
        "is_business_owner":      user_type in ("sme","corporate"),
        "formal_sector":          any(w in q for w in ["salary","employed","employee","civil servant","paye",
                                                        "shell","bank","company","corporate"]),
        "has_pension":            "pension" in q and not any(w in q[max(0,q.find("pension")-10):q.find("pension")+10]
                                                              for w in ["no ","without ","don't have"]),
        "age":                    30,
    }


def _build_portfolio_allocation(request: PortfolioAllocationRequest, recommendations: list,
                                engine_instance=None) -> dict:
    """
    Convert top recommendations into a concrete portfolio allocation.
    Applies Nigerian-context allocation rules:
    - Conservative: 60% fixed income, 25% MMF, 15% equity
    - Moderate:     40% fixed income, 30% equity, 20% MMF, 10% alternative
    - Aggressive:   30% equity, 30% alternative, 25% fixed income, 15% MMF
    """
    total = request.total_investable_ngn
    rp    = request.risk_profile

    # Blueprint allocations
    blueprints = {
        "conservative": [
            ("fixed_income", 0.50), ("savings", 0.25),
            ("fund", 0.15), ("retirement", 0.10)
        ],
        "moderate": [
            ("fixed_income", 0.35), ("equity", 0.25),
            ("fund", 0.20), ("savings", 0.10),
            ("real_estate", 0.05), ("alternative", 0.05)
        ],
        "aggressive": [
            ("equity", 0.35), ("alternative", 0.25),
            ("fixed_income", 0.20), ("fund", 0.10),
            ("real_estate", 0.10)
        ],
    }

    cats_pct = blueprints.get(rp, blueprints["moderate"])
    if not request.include_alternatives:
        cats_pct = [(c, w) for c, w in cats_pct if c != "alternative"]
        # Redistribute removed weight
        total_w = sum(w for _, w in cats_pct)
        cats_pct = [(c, w/total_w) for c, w in cats_pct]

    # Match recommended products to blueprint categories
    prod_by_cat = {}
    for rec in recommendations:
        cat = rec["category"]
        if cat not in prod_by_cat:
            prod_by_cat[cat] = rec

    allocations = []
    used_total = 0.0
    blended_return = 0.0

    for cat, pct in cats_pct:
        amount = total * pct
        prod   = prod_by_cat.get(cat)
        if prod:
            allocations.append({
                "category":         cat,
                "product_id":       prod["product_id"],
                "product_name":     prod["name"],
                "currency":         prod["currency"],
                "allocation_pct":   round(pct * 100, 1),
                "allocation_ngn":   round(amount, 0),
                "expected_return_pct": prod["expected_return_pct_annual"],
                "risk_level":       prod["risk_level"],
                "rationale":        prod["why_recommended"][0] if prod["why_recommended"] else "",
            })
            used_total   += amount
            blended_return += pct * max(prod["expected_return_pct_annual"], 0)

    risk_desc = {
        "conservative": "Capital protection priority. Heavy fixed-income weighting suitable for Nigeria's high-rate environment.",
        "moderate":     "Balanced growth and protection. Mix of equities, fixed income, and funds.",
        "aggressive":   "Maximum growth orientation. Significant equity and alternative exposure.",
    }

    macro = engine_instance.macro["ng_macro"] if engine_instance else {
        "inflation_pct": 24.48, "mpr_pct": 27.5, "fx_usd_ngn": 1580}
    macro_note = (
        f"Portfolio optimised for Nigeria's current macro environment: "
        f"Inflation {macro['inflation_pct']}%, CBN MPR {macro['mpr_pct']}%, "
        f"FX ₦{macro['fx_usd_ngn']}/USD. "
        f"{'USD-denominated products included for FX hedge.' if request.fx_sensitive else ''}"
    )

    return {
        "total_investable_ngn":        total,
        "allocations":                 allocations,
        "expected_blended_return_pct": round(blended_return, 1),
        "risk_summary":                risk_desc.get(rp, ""),
        "macro_note":                  macro_note,
    }


# ── Routes: System ────────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
async def health():
    return {
        "status": "ok",
        "products": len(engine.products_df),
        "macro_regime": engine.macro["regime"],
        "version": engine.metadata["version"],
    }


@app.get("/macro", tags=["System"])
async def get_macro_context():
    """Current Nigerian macroeconomic context used by the recommendation engine."""
    m = engine.macro
    return {
        "regime":           m["regime"],
        "nigeria": {
            **m["ng_macro"],
            "data_sources": ["CBN Monetary Policy Statement Q1 2025",
                             "NBS CPI Report Feb 2025",
                             "Nigeria Banking Crisis History (pydataset/R)"],
        },
        "us_reference": {
            "avg_real_interest_rate": m["us_avg_realint"],
            "avg_inflation":          m["us_avg_infl"],
            "source":                 "statsmodels macrodata (real quarterly data)",
        },
        "investment_implications": {
            "high_inflation": [
                "Favour USD-denominated instruments for FX hedge",
                "Short-tenor naira products preferred (T-bills, MMF)",
                "Real assets (REITs, equities) as inflation hedge",
                "Avoid long-tenor fixed-NGN instruments",
            ],
        }.get(m["regime"], []),
    }


# ── Routes: Products ─────────────────────────────────────────────────────────

@app.get("/products", tags=["Products"])
async def list_products(
    category:   Optional[str]  = Query(None),
    currency:   Optional[str]  = Query(None),
    risk_level: Optional[str]  = Query(None),
    regulated:  Optional[bool] = Query(None),
    max_min_investment_ngn: Optional[float] = Query(None),
):
    df = engine.products_df.copy()
    if category:    df = df[df["category"] == category]
    if currency:    df = df[df["currency"] == currency]
    if risk_level:  df = df[df["risk_level"] == risk_level]
    if regulated is not None: df = df[df["regulated"] == regulated]
    if max_min_investment_ngn is not None:
        df = df[df["min_investment_ngn"] <= max_min_investment_ngn]
    return {
        "count":    len(df),
        "products": df.to_dict("records"),
    }


@app.get("/products/{product_id}", tags=["Products"])
async def get_product(product_id: str):
    row = engine.products_df[engine.products_df["product_id"] == product_id]
    if row.empty:
        raise HTTPException(404, f"Product '{product_id}' not found")
    p = row.iloc[0].to_dict()
    p["similar_products"] = engine.similar_products(product_id, top_n=4)
    return p


# ── Routes: Recommendations ──────────────────────────────────────────────────

@app.post("/recommend", tags=["Recommendations"])
async def recommend(body: UserProfileRequest):
    """
    Full-profile recommendation. Provide detailed financial profile for best results.
    Hybrid model: content-based + macro context + collaborative filter (if user_id given).
    """
    profile = body.model_dump(exclude={"top_n","exclude_categories"})
    return engine.recommend(
        user_profile=profile,
        user_id=body.user_id,
        top_n=body.top_n,
        exclude_categories=body.exclude_categories,
    )


@app.post("/recommend/quick", tags=["Recommendations"])
async def recommend_quick(body: QuickProfileRequest):
    """
    Minimal onboarding recommendation. Just risk profile, goals, and monthly investable amount.
    Perfect for first-time users.
    """
    profile = _profile_from_quick(body)
    return engine.recommend(user_profile=profile, top_n=body.top_n)


@app.post("/recommend/nlp", tags=["Recommendations"])
async def recommend_nlp(body: NLPQueryRequest):
    """
    Natural language query → financial recommendations.
    Parses intent and extracts a financial profile from free text.

    Examples:
    - "I want to protect my savings from naira depreciation with low risk"
    - "I'm a small business owner in Lagos looking for working capital"
    - "I'm in the diaspora and want to invest back home safely"
    - "I need maximum returns, I can take high risk, I have ₦2 million"
    """
    profile = _parse_nlp_query(body.query)
    result  = engine.recommend(
        user_profile=profile,
        user_id=body.user_id,
        top_n=body.top_n,
    )
    result["parsed_profile"] = profile
    result["original_query"] = body.query
    return result


@app.post("/portfolio/allocate", tags=["Portfolio"])
async def allocate_portfolio(body: PortfolioAllocationRequest):
    """
    Generate a concrete portfolio allocation across multiple products.
    Returns category weights + specific product picks + blended expected return.
    """
    # First get recommendations
    profile = {
        "risk_profile":           body.risk_profile,
        "income_level":           body.income_level,
        "goals":                  body.goals,
        "fx_sensitive":           body.fx_sensitive,
        "monthly_investable_ngn": body.total_investable_ngn / 12,
        "investment_horizons":    ["medium_term","long_term"],
        "user_type":              "individual",
        "needs_liquidity":        False,
        "formal_sector":          True,
        "is_business_owner":      False,
        "is_diaspora":            False,
        "has_pension":            False,
        "age":                    35,
    }
    rec_result = engine.recommend(
        user_profile=profile,
        user_id=body.user_id,
        top_n=10,
        log_rec=False,
    )
    allocation = _build_portfolio_allocation(body, rec_result["recommendations"], engine_instance=engine)
    allocation["macro_context"] = rec_result["macro_context"]
    return allocation


# ── Routes: Feedback Loop ────────────────────────────────────────────────────

@app.post("/feedback", tags=["Feedback Loop"])
async def log_interaction(body: InteractionRequest):
    """
    Log a user interaction with a recommended product.
    Actions: view, click, save, apply, reject.
    This data feeds the collaborative filter on next retrain.
    """
    engine.log_interaction(
        user_id=body.user_id,
        product_id=body.product_id,
        action=body.action,
        rating=body.rating,
        session_id=body.session_id,
    )
    return {"status": "logged", "user_id": body.user_id, "product_id": body.product_id, "action": body.action}


@app.post("/feedback/rate", tags=["Feedback Loop"])
async def rate_product(body: RatingRequest):
    """Explicit product rating (1-5 stars). Strongest signal for the collaborative filter."""
    engine.log_interaction(
        user_id=body.user_id,
        product_id=body.product_id,
        action="rate",
        rating=body.rating,
        session_id=body.session_id,
    )
    return {"status": "rated", "user_id": body.user_id, "product_id": body.product_id, "rating": body.rating}


@app.get("/feedback/history/{user_id}", tags=["Feedback Loop"])
async def get_user_history(user_id: str):
    """Retrieve all interactions for a given user."""
    df = engine.get_user_interactions(user_id)
    if df.empty:
        return {"user_id": user_id, "interactions": [], "count": 0}
    return {
        "user_id":      user_id,
        "count":        len(df),
        "interactions": df.to_dict("records"),
    }


@app.get("/feedback/profile/{user_id}", tags=["Feedback Loop"])
async def get_user_profile(user_id: str):
    """Retrieve stored profile for a given user."""
    profile = engine.get_user_profile(user_id)
    if not profile:
        raise HTTPException(404, f"No profile found for user '{user_id}'")
    return {"user_id": user_id, "profile": profile}


# ── Routes: Analytics ────────────────────────────────────────────────────────

@app.get("/analytics", tags=["Analytics"])
async def analytics():
    """Platform-level feedback and engagement analytics."""
    stats = engine.get_feedback_stats()
    # Add product catalogue breakdown
    df = engine.products_df
    stats["product_breakdown"] = {
        "by_category": df.groupby("category").size().to_dict(),
        "by_currency": df.groupby("currency").size().to_dict(),
        "by_risk_level": df.groupby("risk_level").size().to_dict(),
        "avg_expected_return_by_category": (
            df.groupby("category")["expected_return_pct_annual"]
            .mean().round(1).to_dict()
        ),
    }
    stats["macro_context"] = {
        "regime":       engine.macro["regime"],
        "mpr_pct":      engine.macro["ng_macro"]["mpr_pct"],
        "inflation_pct":engine.macro["ng_macro"]["inflation_pct"],
    }
    return stats


# ── Routes: Admin ─────────────────────────────────────────────────────────────

@app.post("/admin/retrain", tags=["Admin"])
async def retrain_collab(background_tasks: BackgroundTasks):
    """
    Retrain the collaborative filter from accumulated feedback interactions.
    Runs in background. Requires ≥10 interactions to proceed.
    """
    background_tasks.add_task(engine.retrain_collab)
    return {"status": "retrain_queued", "message": "Collaborative filter retraining started in background."}


@app.get("/admin/model-info", tags=["Admin"])
async def model_info():
    """Full model metadata including blend weights and data sources."""
    return engine.metadata
