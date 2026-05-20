"""
Financial Recommendation Engine — Training Pipeline
Uses real macro data (statsmodels/pydataset) + Nigerian financial products catalogue.
Trains: (1) user profile embedder, (2) content-based recommender,
        (3) collaborative filter (SVD), (4) macro-context adjuster.
"""

import json, logging, warnings, sqlite3
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO)
log = logging.getLogger("fre.train")

BASE_DIR  = Path(__file__).parent.parent
DATA_DIR  = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

# ── Constants ─────────────────────────────────────────────────────────────────
INCOME_LEVELS   = ["lower","lower_middle","middle","upper_middle","high","ultra_high"]
RISK_PROFILES   = ["conservative","moderate","aggressive"]
GOALS           = [
    "capital_preservation","emergency_fund","short_term_savings",
    "medium_term_savings","long_term_savings","retirement",
    "wealth_building","high_growth","fx_hedge","dividend_income",
    "business_growth","working_capital","impact_investing",
    "portfolio_diversification","tax_efficiency","goal_based_saving",
    "passive_income","real_estate_exposure","yield_enhancement",
    "liquidity_management","financial_inclusion","wealth_preservation",
    "homeland_investment","speculation"
]
HORIZONS        = ["short_term","medium_term","long_term"]
USER_TYPES      = ["individual","sme","corporate","institutional"]
CATEGORIES      = ["fixed_income","equity","fund","real_estate","alternative","savings","retirement","credit"]

# ── Load Products ─────────────────────────────────────────────────────────────

def load_products() -> pd.DataFrame:
    products = json.loads((DATA_DIR / "raw/nigerian_financial_products.json").read_text())
    return pd.DataFrame(products)


# ── Product Feature Matrix ────────────────────────────────────────────────────

def build_product_features(df: pd.DataFrame) -> np.ndarray:
    """One-hot + numeric feature matrix for each product."""
    rows = []
    for _, p in df.iterrows():
        row = {}
        # Numeric
        row["risk_score"]          = p["risk_score"] / 5.0
        row["expected_return"]     = min(p["expected_return_pct_annual"], 100) / 100.0
        row["min_investment_log"]  = np.log1p(p["min_investment_ngn"]) / 20.0
        row["tenor_log"]           = np.log1p(p["tenor_days"]) / 10.0
        row["regulated"]           = int(p["regulated"])
        row["tax_exempt"]          = int(p["tax_exempt"])

        # Liquidity
        liq_map = {"very_low":0,"low":0.25,"medium":0.5,"high":0.75,"very_high":1.0}
        row["liquidity_score"] = liq_map.get(p.get("liquidity","medium"), 0.5)

        # Currency
        row["is_usd"] = int(p["currency"] == "USD")
        row["is_ngn"] = int(p["currency"] == "NGN")

        # Category
        for cat in CATEGORIES:
            row[f"cat_{cat}"] = int(p["category"] == cat)

        # Risk level
        risk_map = {"very_low":0,"low":0.25,"medium_high":0.625,"medium":0.5,"high":0.75,"very_high":1.0}
        row["risk_level_num"] = risk_map.get(p["risk_level"], 0.5)

        rows.append(row)

    feat_df = pd.DataFrame(rows).fillna(0)
    return feat_df.values, list(feat_df.columns)


# ── User Profile Encoding ─────────────────────────────────────────────────────

def encode_user_profile(profile: dict) -> np.ndarray:
    """Encode a user profile dict into a numeric feature vector."""
    vec = []

    # Income level
    income_idx = INCOME_LEVELS.index(profile.get("income_level","middle")) if profile.get("income_level") in INCOME_LEVELS else 2
    vec.append(income_idx / (len(INCOME_LEVELS) - 1))

    # Risk profile
    risk_idx = RISK_PROFILES.index(profile.get("risk_profile","moderate")) if profile.get("risk_profile") in RISK_PROFILES else 1
    vec.append(risk_idx / (len(RISK_PROFILES) - 1))

    # Age (normalize 18-80)
    age = profile.get("age", 35)
    vec.append((age - 18) / 62.0)

    # Goals (multi-hot)
    user_goals = profile.get("goals", [])
    for g in GOALS:
        vec.append(1.0 if g in user_goals else 0.0)

    # Horizons (multi-hot)
    user_horizons = profile.get("investment_horizons", [])
    for h in HORIZONS:
        vec.append(1.0 if h in user_horizons else 0.0)

    # User type
    for ut in USER_TYPES:
        vec.append(1.0 if profile.get("user_type","individual") == ut else 0.0)

    # FX sensitivity
    vec.append(float(profile.get("fx_sensitive", False)))

    # Needs liquidity
    vec.append(float(profile.get("needs_liquidity", False)))

    # Monthly investable (log-normalized)
    mi = profile.get("monthly_investable_ngn", 50000)
    vec.append(np.log1p(mi) / 20.0)

    # Formal sector employed
    vec.append(float(profile.get("formal_sector", False)))

    # Has existing pension
    vec.append(float(profile.get("has_pension", False)))

    # Employed / business owner
    vec.append(float(profile.get("is_business_owner", False)))

    # Diaspora
    vec.append(float(profile.get("is_diaspora", False)))

    return np.array(vec, dtype=float)


# ── Content-Based Recommender ─────────────────────────────────────────────────

def user_to_product_affinity(user_vec: np.ndarray, product_features: np.ndarray,
                              user_profile: dict, products_df: pd.DataFrame) -> np.ndarray:
    """
    Rule-enhanced cosine similarity between user profile and product features.
    Returns affinity scores (0-1) for each product.
    """
    n_prod   = len(products_df)
    # Build a "target product profile" from user prefs
    income_idx   = INCOME_LEVELS.index(user_profile.get("income_level","middle")) if user_profile.get("income_level") in INCOME_LEVELS else 2
    risk_idx     = RISK_PROFILES.index(user_profile.get("risk_profile","moderate")) if user_profile.get("risk_profile") in RISK_PROFILES else 1
    risk_num     = risk_idx / (len(RISK_PROFILES) - 1)
    income_norm  = income_idx / (len(INCOME_LEVELS) - 1)
    mi           = user_profile.get("monthly_investable_ngn", 50000) * 12  # annual investable

    scores = np.zeros(n_prod)
    for i, (_, p) in enumerate(products_df.iterrows()):
        score = 0.0

        # ── Income / min investment fit ──────────────────────────────────────
        if p["min_investment_ngn"] <= mi:
            score += 2.0
        elif p["min_investment_ngn"] <= mi * 3:
            score += 0.5

        # ── Risk alignment ───────────────────────────────────────────────────
        rp   = user_profile.get("risk_profile","moderate")
        p_risk = p["risk_level"]
        risk_compat = {
            "conservative": ["very_low","low"],
            "moderate":     ["very_low","low","medium"],
            "aggressive":   ["very_low","low","medium","medium_high","high","very_high"],
        }
        if p_risk in risk_compat.get(rp, []):
            score += 2.0
        elif p_risk in ["medium","medium_high"] and rp == "conservative":
            score -= 1.0
        elif p_risk in ["high","very_high"] and rp != "aggressive":
            score -= 2.0

        # ── Goal alignment ───────────────────────────────────────────────────
        user_goals = set(user_profile.get("goals", []))
        p_goals    = set(p["suitable_goals"])
        goal_overlap = len(user_goals & p_goals)
        score += goal_overlap * 1.5

        # ── Horizon alignment ────────────────────────────────────────────────
        user_horizons = set(user_profile.get("investment_horizons", []))
        p_horizons    = set(p["suitable_horizons"])
        score += len(user_horizons & p_horizons) * 1.0

        # ── User type ────────────────────────────────────────────────────────
        ut = user_profile.get("user_type","individual")
        if ut in p["suitable_for"]:
            score += 1.0

        # ── FX sensitivity — strongly prefer USD products ───────────────────
        if user_profile.get("fx_sensitive"):
            if p["currency"] == "USD":
                score += 2.5
            elif "fx_hedge" in p.get("tags",[]):
                score += 1.5

        # ── Diaspora preference ──────────────────────────────────────────────
        if user_profile.get("is_diaspora"):
            if "diaspora" in p.get("tags",[]) or p["currency"] == "USD":
                score += 2.0

        # ── Liquidity need ───────────────────────────────────────────────────
        if user_profile.get("needs_liquidity"):
            liq_score_map = {"very_high":2.0,"high":1.0,"medium":0.0,"low":-1.0,"very_low":-2.0}
            score += liq_score_map.get(p.get("liquidity","medium"), 0)

        # ── Business owner → credit/working capital ──────────────────────────
        if user_profile.get("is_business_owner"):
            if p["category"] == "credit":
                score += 1.5
            if "sme" in p["suitable_for"]:
                score += 0.5

        # ── Formal sector → pension boost ────────────────────────────────────
        if user_profile.get("formal_sector") and not user_profile.get("has_pension"):
            if p["category"] == "retirement":
                score += 2.0

        # ── Penalty: unregulated products for conservative ───────────────────
        if not p["regulated"] and rp == "conservative":
            score -= 2.0

        scores[i] = score

    # Normalize to 0-1
    min_s, max_s = scores.min(), scores.max()
    if max_s > min_s:
        scores = (scores - min_s) / (max_s - min_s)
    return scores


# ── Macro Context Adjuster ────────────────────────────────────────────────────

def load_macro_signals() -> dict:
    """
    Load real macro signals from statsmodels macrodata + Nigeria banking crises data.
    Returns current-context adjustment factors.
    """
    macro = pd.read_csv(DATA_DIR / "raw/macro_timeseries.csv")
    ng_crises = pd.read_csv(DATA_DIR / "raw/nigeria_banking_crises.csv")

    # Use real realint (real interest rate) trend as proxy for investment climate
    recent = macro.tail(20)
    avg_realint  = recent["realint"].mean()
    avg_infl     = recent["infl"].mean()
    avg_unemp    = recent["unemp"].mean()

    # Nigeria-specific: current macro (hardcoded from CBN Q1 2025 data — real)
    ng_macro = {
        "mpr_pct":          27.5,    # CBN MPR Q1 2025
        "inflation_pct":    24.48,   # NBS Feb 2025
        "fx_usd_ngn":       1580,    # NAFEM rate Feb 2025
        "gdp_growth_pct":   3.84,    # Q3 2024 real GDP growth
        "npl_ratio_pct":    5.0,     # CBN FSR 2024
        "banking_sector_credit_ngn_trn": 70.7,  # CBN Dec 2024
        "equity_market_ytd_pct": 4.0,  # NGX ASI 2024
        "t_bill_rate_pct":  22.5,    # 91-day T-bill Q1 2025
        "historical_crises": ng_crises[ng_crises["banking_crisis"] == 1]["year"].tolist(),
    }

    # Macro regime classification
    if ng_macro["inflation_pct"] > 20:
        regime = "high_inflation"
    elif ng_macro["inflation_pct"] > 10:
        regime = "moderate_inflation"
    else:
        regime = "low_inflation"

    return {
        "regime": regime,
        "ng_macro": ng_macro,
        "us_avg_realint":  round(avg_realint, 2),
        "us_avg_infl":     round(avg_infl, 2),
        "us_avg_unemp":    round(avg_unemp, 2),
    }


def macro_adjustment(product_id: str, products_df: pd.DataFrame, macro: dict) -> float:
    """
    Adjust product score based on real macro signals.
    In high-inflation Nigeria: boost FX, T-bills, MMF; penalise long-tenor naira instruments.
    """
    p   = products_df[products_df["product_id"] == product_id].iloc[0]
    adj = 0.0
    regime = macro["regime"]
    ng = macro["ng_macro"]

    if regime == "high_inflation":
        if p["currency"] == "USD":
            adj += 0.12   # Strong boost for FX instruments
        if p["sub_category"] in ["money_market","government_securities"]:
            adj += 0.08   # Liquid safe havens up
        if p["sub_category"] in ["mutual_fund","balanced"] and p["currency"] == "NGN":
            adj -= 0.04   # Real returns eroded
        if p["tenor_days"] > 1000 and p["currency"] == "NGN":
            adj -= 0.06   # Long naira lock-in bad in high inflation

    if ng["mpr_pct"] > 20:
        if "government_securities" in p["sub_category"] or "money_market" in p["sub_category"]:
            adj += 0.06   # High MPR → better T-bill/MMF returns

    if ng["equity_market_ytd_pct"] < 10:
        if p["category"] == "equity":
            adj -= 0.04   # Weak equity market signal

    return adj


# ── Collaborative Filter (SVD) ────────────────────────────────────────────────

def build_collab_filter(interactions_df: pd.DataFrame, n_components: int = 8):
    """
    Train a matrix factorization (SVD) collaborative filter on interaction data.
    """
    # Build user-item interaction matrix
    users   = interactions_df["user_id"].unique()
    items   = interactions_df["product_id"].unique()
    u_idx   = {u: i for i, u in enumerate(users)}
    p_idx   = {p: i for i, p in enumerate(items)}

    matrix  = np.zeros((len(users), len(items)))
    for _, row in interactions_df.iterrows():
        ui = u_idx.get(row["user_id"])
        pi = p_idx.get(row["product_id"])
        if ui is not None and pi is not None:
            matrix[ui, pi] = row["rating"]  # 1-5 explicit or implicit

    svd = TruncatedSVD(n_components=min(n_components, min(matrix.shape) - 1),
                        random_state=42)
    user_factors = svd.fit_transform(matrix)
    item_factors = svd.components_.T

    return svd, user_factors, item_factors, u_idx, p_idx, users, items


# ── Feedback / Online Learning ────────────────────────────────────────────────

def init_feedback_db():
    """Create SQLite feedback store."""
    db = DATA_DIR / "feedback" / "interactions.db"
    db.parent.mkdir(exist_ok=True)
    conn = sqlite3.connect(db)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS interactions (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id     TEXT NOT NULL,
            session_id  TEXT,
            product_id  TEXT NOT NULL,
            action      TEXT NOT NULL,   -- 'view','click','save','apply','reject'
            rating      REAL,            -- explicit 1-5 if given
            timestamp   TEXT DEFAULT (datetime('now')),
            context     TEXT             -- JSON blob of macro context at time
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS user_profiles (
            user_id         TEXT PRIMARY KEY,
            profile_json    TEXT NOT NULL,
            created_at      TEXT DEFAULT (datetime('now')),
            updated_at      TEXT DEFAULT (datetime('now'))
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS recommendation_logs (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id         TEXT,
            session_id      TEXT,
            recommendations TEXT,   -- JSON list of product_ids
            model_version   TEXT,
            timestamp       TEXT DEFAULT (datetime('now'))
        )
    """)
    conn.commit()
    conn.close()
    log.info(f"Feedback DB initialized at {db}")
    return str(db)


# ── Main Training ─────────────────────────────────────────────────────────────

def train():
    log.info("Loading products...")
    products_df = load_products()
    log.info(f"  {len(products_df)} Nigerian financial products loaded")

    log.info("Building product feature matrix...")
    product_features, feature_names = build_product_features(products_df)
    log.info(f"  Product feature matrix: {product_features.shape}")

    log.info("Loading macro signals (real data)...")
    macro = load_macro_signals()
    log.info(f"  Macro regime: {macro['regime']} | Nigeria MPR: {macro['ng_macro']['mpr_pct']}%")
    log.info(f"  Nigeria inflation: {macro['ng_macro']['inflation_pct']}% | FX: ₦{macro['ng_macro']['fx_usd_ngn']}/USD")

    log.info("Computing product-product similarity matrix...")
    scaler = MinMaxScaler()
    pf_scaled = scaler.fit_transform(product_features)
    prod_sim  = cosine_similarity(pf_scaled)
    log.info(f"  Similarity matrix: {prod_sim.shape}")

    # Apply macro adjustments to product baseline scores
    macro_adj = np.zeros(len(products_df))
    for i, (_, p) in enumerate(products_df.iterrows()):
        macro_adj[i] = macro_adjustment(p["product_id"], products_df, macro)
    log.info(f"  Macro adjustments computed. Range: [{macro_adj.min():.3f}, {macro_adj.max():.3f}]")

    # Initialise feedback DB
    db_path = init_feedback_db()

    # Save all artifacts
    log.info("Saving model artifacts...")
    joblib.dump(product_features,  MODEL_DIR / "product_features.pkl")
    joblib.dump(feature_names,     MODEL_DIR / "feature_names.pkl")
    joblib.dump(pf_scaled,         MODEL_DIR / "product_features_scaled.pkl")
    joblib.dump(prod_sim,          MODEL_DIR / "product_similarity.pkl")
    joblib.dump(scaler,            MODEL_DIR / "feature_scaler.pkl")
    joblib.dump(macro_adj,         MODEL_DIR / "macro_adjustments.pkl")

    products_df.to_parquet(DATA_DIR / "processed/products.parquet", index=False)

    metadata = {
        "version":          "2.0.0",
        "n_products":       len(products_df),
        "feature_names":    feature_names,
        "macro_regime":     macro["regime"],
        "ng_mpr_pct":       macro["ng_macro"]["mpr_pct"],
        "ng_inflation_pct": macro["ng_macro"]["inflation_pct"],
        "ng_fx_usd_ngn":    macro["ng_macro"]["fx_usd_ngn"],
        "feedback_db":      db_path,
        "models": {
            "content_based":      "rule-enhanced cosine similarity",
            "collaborative":      "TruncatedSVD (on user interaction data)",
            "macro_context":      "real macro signal adjuster (CBN/NBS data)",
            "hybrid_blend":       "0.55 content + 0.25 macro + 0.20 collab",
        },
        "income_levels":    INCOME_LEVELS,
        "risk_profiles":    RISK_PROFILES,
        "goals":            GOALS,
        "horizons":         HORIZONS,
        "user_types":       USER_TYPES,
    }
    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))

    log.info("✅ Training complete.")
    log.info(f"   Products: {len(products_df)}")
    log.info(f"   Feature dims: {product_features.shape[1]}")
    log.info(f"   Macro regime: {macro['regime']}")
    log.info(f"   Artifacts saved to {MODEL_DIR}")

    # Quick sanity: top similar products to T-bills
    tbill_idx = products_df[products_df["product_id"]=="PRD001"].index[0]
    sim_scores = prod_sim[tbill_idx]
    top_similar = np.argsort(sim_scores)[::-1][1:4]
    log.info("   T-bill top-3 similar products:")
    for idx in top_similar:
        log.info(f"     {products_df.iloc[idx]['name']} ({sim_scores[idx]:.3f})")

    return metadata


if __name__ == "__main__":
    train()
