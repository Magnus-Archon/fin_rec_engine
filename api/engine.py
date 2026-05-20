"""
Financial Recommendation Engine — Core
Hybrid model: Content-Based + Macro Context + Collaborative Filter + Feedback Loop
"""

import json, sqlite3, logging, uuid
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from datetime import datetime
from typing import Optional

from .train import (
    load_products, encode_user_profile,
    user_to_product_affinity, macro_adjustment,
    load_macro_signals, build_collab_filter,
    INCOME_LEVELS, RISK_PROFILES, GOALS, HORIZONS, USER_TYPES
)

log = logging.getLogger("fre.engine")


class RecommendationEngine:
    """
    Hybrid multi-model recommendation engine for Nigerian financial products.

    Architecture:
        1. Content-Based Model  (55%) — rule-enhanced cosine similarity on product features
        2. Macro Context Model  (25%) — adjusts scores with real CBN/NBS macro signals
        3. Collaborative Filter (20%) — SVD on user interaction history (grows with feedback)

    Feedback Loop:
        All interactions (view, click, save, apply, reject, rate) are stored in SQLite.
        The collaborative filter is retrained on demand via /admin/retrain.
        Score blending weights auto-shift toward collab as interaction data grows.
    """

    BLEND_CONTENT = 0.55
    BLEND_MACRO   = 0.25
    BLEND_COLLAB  = 0.20
    MIN_COLLAB_INTERACTIONS = 10  # need this many before collab filter is trusted

    def __init__(self, base_dir: Path):
        self.base_dir = base_dir
        self.data_dir  = base_dir / "data"
        self.model_dir = base_dir / "models"
        self.db_path   = str(self.data_dir / "feedback" / "interactions.db")

        self._load_artifacts()
        log.info(f"Engine ready — {len(self.products_df)} products | regime: {self.macro['regime']}")

    # ── Load ──────────────────────────────────────────────────────────────────

    def _load_artifacts(self):
        self.products_df     = pd.read_parquet(self.data_dir / "processed/products.parquet")
        self.product_features= joblib.load(self.model_dir / "product_features.pkl")
        self.product_features_scaled = joblib.load(self.model_dir / "product_features_scaled.pkl")
        self.product_sim     = joblib.load(self.model_dir / "product_similarity.pkl")
        self.macro_adj       = joblib.load(self.model_dir / "macro_adjustments.pkl")
        self.metadata        = json.loads((self.model_dir / "metadata.json").read_text())
        self.macro           = load_macro_signals()

        # Collab filter — load if trained, else None
        collab_path = self.model_dir / "collab_model.pkl"
        if collab_path.exists():
            self.collab_data = joblib.load(collab_path)
        else:
            self.collab_data = None

        # Product lookup
        self.pid_to_idx = {p: i for i, p in enumerate(self.products_df["product_id"])}

    # ── Feedback DB ───────────────────────────────────────────────────────────

    def _db_conn(self):
        return sqlite3.connect(self.db_path)

    def log_interaction(self, user_id: str, product_id: str, action: str,
                        rating: Optional[float] = None, session_id: Optional[str] = None):
        """Record a user-product interaction."""
        with self._db_conn() as conn:
            conn.execute(
                """INSERT INTO interactions (user_id, session_id, product_id, action, rating, context)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (user_id, session_id, product_id, action, rating,
                 json.dumps({"regime": self.macro["regime"],
                             "mpr": self.macro["ng_macro"]["mpr_pct"],
                             "infl": self.macro["ng_macro"]["inflation_pct"]}))
            )

    def log_recommendation(self, user_id: str, product_ids: list, session_id: str):
        with self._db_conn() as conn:
            conn.execute(
                """INSERT INTO recommendation_logs (user_id, session_id, recommendations, model_version)
                   VALUES (?, ?, ?, ?)""",
                (user_id, session_id, json.dumps(product_ids), self.metadata["version"])
            )

    def upsert_user_profile(self, user_id: str, profile: dict):
        with self._db_conn() as conn:
            conn.execute(
                """INSERT INTO user_profiles (user_id, profile_json, updated_at)
                   VALUES (?, ?, datetime('now'))
                   ON CONFLICT(user_id) DO UPDATE SET
                   profile_json=excluded.profile_json,
                   updated_at=excluded.updated_at""",
                (user_id, json.dumps(profile))
            )

    def get_user_profile(self, user_id: str) -> Optional[dict]:
        with self._db_conn() as conn:
            row = conn.execute(
                "SELECT profile_json FROM user_profiles WHERE user_id=?", (user_id,)
            ).fetchone()
        return json.loads(row[0]) if row else None

    def get_user_interactions(self, user_id: str) -> pd.DataFrame:
        with self._db_conn() as conn:
            df = pd.read_sql(
                "SELECT * FROM interactions WHERE user_id=? ORDER BY timestamp DESC",
                conn, params=(user_id,)
            )
        return df

    def get_all_interactions(self) -> pd.DataFrame:
        with self._db_conn() as conn:
            df = pd.read_sql("SELECT user_id, product_id, action, rating FROM interactions", conn)
        if df.empty:
            return df
        # Convert actions to implicit ratings if no explicit rating
        action_weights = {"view":1,"click":2,"save":3,"apply":4,"reject":-1}
        df["implicit_rating"] = df["action"].map(action_weights)
        df["final_rating"] = df["rating"].fillna(df["implicit_rating"])
        return df

    def get_feedback_stats(self) -> dict:
        with self._db_conn() as conn:
            total = conn.execute("SELECT COUNT(*) FROM interactions").fetchone()[0]
            users = conn.execute("SELECT COUNT(DISTINCT user_id) FROM interactions").fetchone()[0]
            recs  = conn.execute("SELECT COUNT(*) FROM recommendation_logs").fetchone()[0]
            top_clicked = pd.read_sql(
                """SELECT product_id, COUNT(*) as cnt FROM interactions
                   WHERE action IN ('click','save','apply')
                   GROUP BY product_id ORDER BY cnt DESC LIMIT 5""", conn
            ).to_dict("records")
        return {
            "total_interactions": total,
            "unique_users": users,
            "total_recommendations_served": recs,
            "top_engaged_products": top_clicked,
        }

    # ── Scoring ───────────────────────────────────────────────────────────────

    def _content_scores(self, user_profile: dict) -> np.ndarray:
        return user_to_product_affinity(
            encode_user_profile(user_profile),
            self.product_features,
            user_profile,
            self.products_df
        )

    def _collab_scores(self, user_id: str) -> Optional[np.ndarray]:
        """Return collaborative filter scores if enough data exists."""
        if self.collab_data is None:
            return None
        interactions = self.get_all_interactions()
        if interactions.empty or len(interactions) < self.MIN_COLLAB_INTERACTIONS:
            return None
        uid_map = self.collab_data["u_idx"]
        if user_id not in uid_map:
            return None
        u_idx      = uid_map[user_id]
        u_factors  = self.collab_data["user_factors"][u_idx]
        i_factors  = self.collab_data["item_factors"]
        scores     = u_factors @ i_factors.T
        # Map to product indices
        out = np.zeros(len(self.products_df))
        pid_map = self.collab_data["p_idx"]
        for pid, pi in pid_map.items():
            prod_idx = self.pid_to_idx.get(pid)
            if prod_idx is not None:
                out[prod_idx] = scores[pi]
        # Normalize
        if out.max() > out.min():
            out = (out - out.min()) / (out.max() - out.min())
        return out

    def _blend_scores(self, content: np.ndarray, macro_adj: np.ndarray,
                       collab: Optional[np.ndarray], n_interactions: int) -> np.ndarray:
        """Dynamically blend model scores based on data availability."""
        if collab is not None and n_interactions >= self.MIN_COLLAB_INTERACTIONS:
            # Shift weight toward collab as data grows (max 40%)
            collab_w = min(0.40, 0.20 + (n_interactions / 500) * 0.20)
            content_w = 1.0 - collab_w - 0.20
            macro_w   = 0.20
        else:
            content_w = self.BLEND_CONTENT
            macro_w   = self.BLEND_MACRO
            collab_w  = 0.0

        blended = content * content_w + macro_adj * macro_w
        if collab is not None and collab_w > 0:
            blended += collab * collab_w

        # Normalize
        if blended.max() > blended.min():
            blended = (blended - blended.min()) / (blended.max() - blended.min())
        return blended

    # ── Explanations ─────────────────────────────────────────────────────────

    def _explain(self, product: pd.Series, user_profile: dict, score: float,
                  macro_adj_val: float) -> list:
        reasons = []
        rp = user_profile.get("risk_profile","moderate")
        goals = set(user_profile.get("goals",[]))
        horizons = set(user_profile.get("investment_horizons",[]))

        # Risk alignment
        risk_ok = {"conservative":["very_low","low"],
                   "moderate":["very_low","low","medium"],
                   "aggressive":["very_low","low","medium","medium_high","high","very_high"]}
        if product["risk_level"] in risk_ok.get(rp,[]):
            reasons.append(f"✅ Risk level ({product['risk_level'].replace('_',' ')}) matches your {rp} profile")

        # Goal overlap
        p_goals = set(product["suitable_goals"])
        matched_goals = goals & p_goals
        if matched_goals:
            g_str = ", ".join(list(matched_goals)[:2]).replace("_"," ")
            reasons.append(f"✅ Aligns with your goals: {g_str}")

        # FX / inflation hedge
        if user_profile.get("fx_sensitive") and product["currency"] == "USD":
            reasons.append("✅ USD-denominated — protects against naira depreciation (₦1,580/USD)")

        # Macro boost
        if macro_adj_val > 0.05:
            if self.macro["regime"] == "high_inflation":
                reasons.append(f"📊 Macro boost: favoured in Nigeria's current high-inflation regime ({self.macro['ng_macro']['inflation_pct']}% CPI)")

        # Liquidity
        if user_profile.get("needs_liquidity") and product["liquidity"] in ["high","very_high"]:
            reasons.append(f"✅ High liquidity — accessible when you need funds")

        # Return
        ret = product["expected_return_pct_annual"]
        if ret > 0:
            reasons.append(f"💰 Expected return: {ret:.1f}% p.a.")

        # Accessibility
        min_inv = product["min_investment_ngn"]
        if min_inv <= 10000:
            reasons.append(f"✅ Very accessible — starts from ₦{min_inv:,.0f}")

        # Regulated
        if product["regulated"]:
            reasons.append(f"🛡️ Regulated by {product['regulator']}")

        # Tax
        if product["tax_exempt"]:
            reasons.append("💡 Tax-exempt returns")

        if not reasons:
            reasons.append("📈 Recommended based on your overall financial profile")

        return reasons[:5]  # max 5 reasons

    # ── Similar Products ─────────────────────────────────────────────────────

    def similar_products(self, product_id: str, top_n: int = 4) -> list:
        idx = self.pid_to_idx.get(product_id)
        if idx is None:
            return []
        sims = self.product_sim[idx]
        top  = np.argsort(sims)[::-1][1:top_n+1]
        results = []
        for i in top:
            p = self.products_df.iloc[i]
            results.append({
                "product_id":   p["product_id"],
                "name":         p["name"],
                "category":     p["category"],
                "similarity":   round(float(sims[i]), 3),
                "risk_level":   p["risk_level"],
                "expected_return_pct_annual": p["expected_return_pct_annual"],
            })
        return results

    # ── Main Recommend ────────────────────────────────────────────────────────

    def recommend(self, user_profile: dict, user_id: Optional[str] = None,
                  top_n: int = 5, exclude_categories: list = None,
                  log_rec: bool = True) -> dict:
        """
        Full hybrid recommendation pipeline.
        Returns ranked products with scores, explanations, and macro context.
        """
        session_id = str(uuid.uuid4())[:8]

        # 1. Content-based scores
        content_scores = self._content_scores(user_profile)

        # 2. Macro adjustment
        macro_scores = self.macro_adj.copy()
        if macro_scores.max() > macro_scores.min():
            macro_scores = (macro_scores - macro_scores.min()) / (macro_scores.max() - macro_scores.min())

        # 3. Collaborative filter
        n_interactions = 0
        collab_scores  = None
        if user_id:
            interactions = self.get_user_interactions(user_id)
            n_interactions = len(interactions)
            collab_scores = self._collab_scores(user_id)

        # 4. Blend
        final_scores = self._blend_scores(content_scores, macro_scores, collab_scores, n_interactions)

        # 5. Build results
        results = []
        for i, (_, p) in enumerate(self.products_df.iterrows()):
            if exclude_categories and p["category"] in exclude_categories:
                continue
            # Hard filter: min investment must be affordable
            annual_cap = user_profile.get("monthly_investable_ngn", 50000) * 12
            if p["min_investment_ngn"] > annual_cap * 5 and annual_cap < 5_000_000:
                continue
            # Risk hard filter for conservative
            if user_profile.get("risk_profile") == "conservative" and p["risk_score"] >= 4:
                continue

            macro_adj_val = self.macro_adj[i]
            explanations  = self._explain(p, user_profile, float(final_scores[i]), macro_adj_val)

            results.append({
                "product_id":   p["product_id"],
                "name":         p["name"],
                "category":     p["category"],
                "sub_category": p["sub_category"],
                "issuer":       p["issuer"],
                "currency":     p["currency"],
                "min_investment_ngn":           p["min_investment_ngn"],
                "expected_return_pct_annual":   p["expected_return_pct_annual"],
                "risk_level":   p["risk_level"],
                "risk_score":   p["risk_score"],
                "liquidity":    p["liquidity"],
                "regulated":    bool(p["regulated"]),
                "tax_exempt":   bool(p["tax_exempt"]),
                "tenor_days":   int(p["tenor_days"]),
                "nigerian_context": p["nigerian_context"],
                "tags":         p["tags"],
                "score":        round(float(final_scores[i]) * 100, 1),
                "score_breakdown": {
                    "content_score": round(float(content_scores[i]) * 100, 1),
                    "macro_adjustment": round(float(macro_adj_val) * 100, 1),
                    "collab_score": round(float(collab_scores[i]) * 100, 1) if collab_scores is not None else None,
                },
                "why_recommended": explanations,
                "similar_products": self.similar_products(p["product_id"], top_n=3),
            })

        results.sort(key=lambda x: x["score"], reverse=True)
        top_results = results[:top_n]

        # Log recommendation
        if user_id and log_rec:
            self.log_recommendation(user_id, [r["product_id"] for r in top_results], session_id)
            self.upsert_user_profile(user_id, user_profile)

        return {
            "session_id": session_id,
            "user_id":    user_id,
            "top_n":      top_n,
            "macro_context": {
                "regime":       self.macro["regime"],
                "mpr_pct":      self.macro["ng_macro"]["mpr_pct"],
                "inflation_pct":self.macro["ng_macro"]["inflation_pct"],
                "fx_usd_ngn":   self.macro["ng_macro"]["fx_usd_ngn"],
                "equity_ytd":   self.macro["ng_macro"]["equity_market_ytd_pct"],
            },
            "model_blend": {
                "content_based":      f"{int(self.BLEND_CONTENT*100)}%",
                "macro_context":      f"{int(self.BLEND_MACRO*100)}%",
                "collaborative":      f"{int(self.BLEND_COLLAB*100)}%" if collab_scores is not None else "0% (insufficient data)",
                "user_interactions":  n_interactions,
            },
            "recommendations": top_results,
        }

    # ── Retrain Collab Filter ─────────────────────────────────────────────────

    def retrain_collab(self) -> dict:
        """Retrain collaborative filter from accumulated feedback."""
        interactions = self.get_all_interactions()
        if len(interactions) < self.MIN_COLLAB_INTERACTIONS:
            return {"status": "skipped", "reason": f"Need ≥{self.MIN_COLLAB_INTERACTIONS} interactions, have {len(interactions)}"}

        interactions_clean = interactions[["user_id","product_id","final_rating"]].copy()
        interactions_clean.columns = ["user_id","product_id","rating"]

        svd, u_factors, i_factors, u_idx, p_idx, users, items = build_collab_filter(interactions_clean)
        collab_data = {
            "svd": svd,
            "user_factors": u_factors,
            "item_factors": i_factors,
            "u_idx": u_idx,
            "p_idx": p_idx,
            "users": users,
            "items": items,
        }
        joblib.dump(collab_data, self.model_dir / "collab_model.pkl")
        self.collab_data = collab_data
        log.info(f"Collab filter retrained: {len(users)} users × {len(items)} products")
        return {
            "status":    "retrained",
            "n_users":   len(users),
            "n_products":len(items),
            "n_interactions": len(interactions),
        }
