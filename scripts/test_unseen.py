"""
Unseen-Data Tests — Nigerian Financial Recommendation Engine
=============================================================
These test profiles were NOT used during training or feature engineering.
They represent realistic Nigerian financial personas to validate the engine
gives sensible, Nigeria-appropriate recommendations.
"""

import sys, json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from api.engine import RecommendationEngine
from api.main import _parse_nlp_query, _build_portfolio_allocation
from api.schemas import PortfolioAllocationRequest

BASE_DIR = Path(__file__).parent.parent
engine = RecommendationEngine(BASE_DIR)

PASS = "✅ PASS"
FAIL = "❌ FAIL"
SEP  = "─" * 60

def check(condition, msg):
    status = PASS if condition else FAIL
    print(f"  {status}  {msg}")
    return condition


# ── TEST PROFILES (never seen during training) ────────────────────────────────

UNSEEN_PROFILES = [
    {
        "_name": "Chidinma — Young Lagos Professional",
        "_description": "26-yr-old female banker, formal sector, moderate saver, FX-aware",
        "risk_profile": "moderate",
        "income_level": "upper_middle",
        "monthly_investable_ngn": 250000,
        "goals": ["wealth_building", "fx_hedge", "short_term_savings"],
        "investment_horizons": ["short_term", "medium_term"],
        "fx_sensitive": True,
        "needs_liquidity": True,
        "user_type": "individual",
        "formal_sector": True,
        "is_business_owner": False,
        "is_diaspora": False,
        "has_pension": True,
        "age": 26,
        "_expect_top_categories": ["savings", "fixed_income", "fund"],
        "_expect_usd_product": True,
        "_expect_regulated": True,
    },
    {
        "_name": "Musa — Kano SME Textile Trader",
        "_description": "48-yr-old male, small textile business, conservative, needs working capital",
        "risk_profile": "conservative",
        "income_level": "middle",
        "monthly_investable_ngn": 80000,
        "goals": ["working_capital", "capital_preservation", "emergency_fund"],
        "investment_horizons": ["short_term"],
        "fx_sensitive": False,
        "needs_liquidity": True,
        "user_type": "sme",
        "formal_sector": False,
        "is_business_owner": True,
        "is_diaspora": False,
        "has_pension": False,
        "age": 48,
        "_expect_top_categories": ["fixed_income", "savings", "credit"],
        "_expect_usd_product": False,
        "_expect_regulated": True,
        "_expect_no_high_risk": True,
    },
    {
        "_name": "Folake — UK Diaspora Returnee",
        "_description": "39-yr-old diaspora, wants to invest back home, dollar-hedged, impact-focused",
        "risk_profile": "moderate",
        "income_level": "high",
        "monthly_investable_ngn": 1500000,
        "goals": ["fx_hedge", "impact_investing", "real_estate_exposure", "homeland_investment"],
        "investment_horizons": ["medium_term", "long_term"],
        "fx_sensitive": True,
        "needs_liquidity": False,
        "user_type": "individual",
        "formal_sector": True,
        "is_business_owner": False,
        "is_diaspora": True,
        "has_pension": True,
        "age": 39,
        "_expect_top_categories": ["fixed_income", "savings", "real_estate"],
        "_expect_usd_product": True,
        "_expect_diaspora_product": True,
    },
    {
        "_name": "Emeka — Lagos Aggressive Investor",
        "_description": "34-yr-old tech entrepreneur, high risk, long horizon, wants maximum growth",
        "risk_profile": "aggressive",
        "income_level": "ultra_high",
        "monthly_investable_ngn": 5000000,
        "goals": ["high_growth", "portfolio_diversification", "wealth_building"],
        "investment_horizons": ["long_term"],
        "fx_sensitive": False,
        "needs_liquidity": False,
        "user_type": "individual",
        "formal_sector": False,
        "is_business_owner": True,
        "is_diaspora": False,
        "has_pension": False,
        "age": 34,
        "_expect_top_categories": ["equity", "alternative", "fixed_income"],
        "_expect_usd_product": False,
        "_expect_high_return": True,  # top rec > 25% expected return
    },
    {
        "_name": "Ngozi — Retired Civil Servant",
        "_description": "62-yr-old retired, very conservative, needs stable income monthly, pension holder",
        "risk_profile": "conservative",
        "income_level": "lower_middle",
        "monthly_investable_ngn": 30000,
        "goals": ["capital_preservation", "passive_income", "emergency_fund"],
        "investment_horizons": ["short_term"],
        "fx_sensitive": False,
        "needs_liquidity": True,
        "user_type": "individual",
        "formal_sector": False,
        "is_business_owner": False,
        "is_diaspora": False,
        "has_pension": True,
        "age": 62,
        "_expect_top_categories": ["fixed_income", "savings", "fund"],
        "_expect_no_high_risk": True,
        "_expect_regulated": True,
        "_expect_affordable": True,  # min investment ≤ 50000
    },
    {
        "_name": "Adetola — Lagos Corporate Treasurer",
        "_description": "Corporate entity, large cash balance, short tenor, NGN and USD, needs yield",
        "risk_profile": "moderate",
        "income_level": "ultra_high",
        "monthly_investable_ngn": 50000000,
        "goals": ["yield_enhancement", "liquidity_management", "fx_hedge", "cash_management"],
        "investment_horizons": ["short_term"],
        "fx_sensitive": True,
        "needs_liquidity": True,
        "user_type": "corporate",
        "formal_sector": True,
        "is_business_owner": True,
        "is_diaspora": False,
        "has_pension": False,
        "age": 45,
        "_expect_top_categories": ["fixed_income", "savings", "fund"],
        "_expect_usd_product": True,
        "_expect_regulated": True,
    },
]

NLP_QUERIES = [
    {
        "query": "I'm a market woman in Onitsha selling fabric, I want to save small small for my children school fees",
        "_expect_risk": "conservative",
        "_expect_goal_contains": "short_term_savings",
        "_expect_affordable": True,
    },
    {
        "query": "My company wants to hedge against dollar risk and deploy idle cash in short-term instruments",
        "_expect_risk": "moderate",
        "_expect_fx": True,
        "_expect_goal_contains": "fx_hedge",
    },
    {
        "query": "I live in London and want maximum exposure to Nigerian startups and high growth, I can invest $50,000",
        "_expect_risk": "aggressive",
        "_expect_diaspora": True,
        "_expect_goal_contains": "high_growth",
    },
    {
        "query": "I just retired from Shell after 30 years and I want safe investments that pay monthly income",
        "_expect_risk": "conservative",
        "_expect_goal_contains": "passive_income",
    },
]


def test_profile_recommendations():
    print(f"\n{SEP}")
    print("TEST SUITE 1 — Full Profile Recommendations (Unseen Personas)")
    print(SEP)

    all_pass = True
    for profile in UNSEEN_PROFILES:
        name = profile.pop("_name")
        desc = profile.pop("_description")
        expect_cats   = profile.pop("_expect_top_categories", [])
        expect_usd    = profile.pop("_expect_usd_product", False)
        expect_diaspor= profile.pop("_expect_diaspora_product", False)
        expect_reg    = profile.pop("_expect_regulated", False)
        expect_norisk = profile.pop("_expect_no_high_risk", False)
        expect_hiretn = profile.pop("_expect_high_return", False)
        expect_afford = profile.pop("_expect_affordable", False)

        print(f"\n👤 {name}")
        print(f"   {desc}")

        result = engine.recommend(profile.copy(), top_n=5)
        recs   = result["recommendations"]
        top    = recs[0] if recs else {}
        all_cats    = [r["category"] for r in recs]
        all_tags    = [t for r in recs for t in r.get("tags",[])]
        top_score   = top.get("score", 0)
        top_ret     = top.get("expected_return_pct_annual", 0)

        print(f"   Macro regime: {result['macro_context']['regime']}")
        print(f"   Top 5 recs:  {[r['name'][:30] for r in recs]}")
        print(f"   Top score:   {top_score}%")

        p1 = check(top_score >= 50, f"Top recommendation score ≥ 50% (got {top_score}%)")
        p2 = check(any(c in all_cats for c in expect_cats),
                   f"Expected category in results ({expect_cats} ∩ {all_cats})")
        p3 = check(not expect_usd or any(r["currency"]=="USD" for r in recs),
                   "USD product included for FX-sensitive user")
        p4 = check(not expect_reg or all(r["regulated"] for r in recs[:3]),
                   "Top 3 recommendations are regulated products")
        p5 = check(not expect_norisk or all(r["risk_score"] <= 3 for r in recs),
                   "No high-risk products for conservative user")
        p6 = check(not expect_hiretn or top_ret > 25,
                   f"Top return > 25% for aggressive user (got {top_ret}%)")
        p7 = check(not expect_afford or top.get("min_investment_ngn",0) <= 50000,
                   f"Affordable min investment ≤ ₦50K (got ₦{top.get('min_investment_ngn',0):,})")
        p8 = check(not expect_diaspor or "diaspora" in all_tags or any(r["currency"]=="USD" for r in recs),
                   "Diaspora-friendly product included")

        passed = all([p1,p2,p3,p4,p5,p6,p7,p8])
        all_pass &= passed
        print(f"   {'✅ ALL PASSED' if passed else '❌ SOME FAILED'}")

        # Restore profile keys for next iteration
        profile["_name"] = name

    return all_pass


def test_nlp_queries():
    print(f"\n{SEP}")
    print("TEST SUITE 2 — NLP Query Parser (Unseen Queries)")
    print(SEP)

    all_pass = True
    for test in NLP_QUERIES:
        query        = test["query"]
        expect_risk  = test.get("_expect_risk")
        expect_fx    = test.get("_expect_fx", False)
        expect_goal  = test.get("_expect_goal_contains")
        expect_diaspor= test.get("_expect_diaspora", False)
        expect_afford = test.get("_expect_affordable", False)

        print(f'\n💬 Query: "{query[:70]}…"' if len(query)>70 else f'\n💬 Query: "{query}"')

        profile = _parse_nlp_query(query)
        result  = engine.recommend(profile, top_n=5)
        recs    = result["recommendations"]
        top     = recs[0] if recs else {}

        print(f"   Parsed risk:  {profile['risk_profile']}")
        print(f"   Parsed goals: {profile['goals']}")
        print(f"   Top rec:      {top.get('name','N/A')} ({top.get('score',0)}%)")

        p1 = check(not expect_risk or profile["risk_profile"] == expect_risk,
                   f"Risk parsed correctly: expected {expect_risk}, got {profile['risk_profile']}")
        p2 = check(not expect_goal or expect_goal in profile["goals"],
                   f"Goal '{expect_goal}' detected in parsed profile")
        p3 = check(not expect_fx or profile.get("fx_sensitive"),
                   "FX sensitivity detected")
        p4 = check(not expect_diaspor or profile.get("is_diaspora"),
                   "Diaspora status detected")
        p5 = check(len(recs) >= 3, f"At least 3 recommendations returned (got {len(recs)})")
        p6 = check(top.get("score",0) >= 40, f"Top score ≥ 40% (got {top.get('score',0)}%)")
        p7 = check(not expect_afford or top.get("min_investment_ngn",0) <= 50000,
                   "Affordable product recommended (min ≤ ₦50K)")

        passed = all([p1,p2,p3,p4,p5,p6,p7])
        all_pass &= passed
        print(f"   {'✅ ALL PASSED' if passed else '❌ SOME FAILED'}")

    return all_pass


def test_portfolio_allocation():
    print(f"\n{SEP}")
    print("TEST SUITE 3 — Portfolio Allocator (Unseen Amounts)")
    print(SEP)

    cases = [
        {"risk_profile":"conservative", "total_investable_ngn":500000,
         "goals":["capital_preservation","emergency_fund"], "income_level":"lower_middle",
         "fx_sensitive":False, "include_alternatives":False,
         "_min_return":10, "_check_affordable": True},
        {"risk_profile":"moderate", "total_investable_ngn":10000000,
         "goals":["wealth_building","fx_hedge"], "income_level":"upper_middle",
         "fx_sensitive":True, "include_alternatives":False,
         "_min_return":15, "_check_usd":True},
        {"risk_profile":"aggressive", "total_investable_ngn":50000000,
         "goals":["high_growth","portfolio_diversification"], "income_level":"ultra_high",
         "fx_sensitive":False, "include_alternatives":True,
         "_min_return":20, "_check_alts":True},
    ]

    all_pass = True
    for case in cases:
        min_ret     = case.pop("_min_return")
        check_usd   = case.pop("_check_usd", False)
        check_alts  = case.pop("_check_alts", False)
        check_afford= case.pop("_check_affordable", False)

        print(f"\n💼 Portfolio: {case['risk_profile']} | ₦{case['total_investable_ngn']:,.0f}")

        req = PortfolioAllocationRequest(**case)
        profile = {
            "risk_profile": req.risk_profile, "income_level": req.income_level,
            "goals": req.goals, "fx_sensitive": req.fx_sensitive,
            "monthly_investable_ngn": req.total_investable_ngn / 12,
            "investment_horizons": ["medium_term","long_term"],
            "user_type": "individual", "needs_liquidity": False,
            "formal_sector": True, "is_business_owner": False,
            "is_diaspora": False, "has_pension": False, "age": 35,
        }
        recs_result = engine.recommend(profile, top_n=10, log_rec=False)

        # Build allocation using same logic as the API route
        from api.main import _build_portfolio_allocation
        alloc = _build_portfolio_allocation(req, recs_result["recommendations"], engine_instance=engine)
        allocs = alloc["allocations"]
        total_pct = sum(a["allocation_pct"] for a in allocs)
        blend_ret = alloc["expected_blended_return_pct"]

        print(f"   Allocations:  {len(allocs)} categories")
        print(f"   Total %:      {total_pct:.1f}%")
        print(f"   Blended ret:  {blend_ret}%")
        print(f"   Macro note:   {alloc['macro_note'][:80]}…")
        for a in allocs:
            print(f"     {a['allocation_pct']:5.1f}%  {a['product_name'][:40]} ({a['currency']})")

        p1 = check(abs(total_pct - 100) <= 1, f"Allocations sum to ~100% (got {total_pct:.1f}%)")
        p2 = check(blend_ret >= min_ret, f"Blended return ≥ {min_ret}% (got {blend_ret}%)")
        p3 = check(len(allocs) >= 2, f"At least 2 asset classes allocated (got {len(allocs)})")
        p4 = check(not check_usd or any(a["currency"]=="USD" for a in allocs),
                   "USD allocation present for FX-sensitive portfolio")
        p5 = check("high_inflation" in alloc["macro_note"] or "inflation" in alloc["macro_note"].lower(),
                   "Macro context referenced in portfolio note")

        passed = all([p1,p2,p3,p4,p5])
        all_pass &= passed
        print(f"   {'✅ ALL PASSED' if passed else '❌ SOME FAILED'}")

    return all_pass


def test_feedback_loop():
    print(f"\n{SEP}")
    print("TEST SUITE 4 — Feedback Loop")
    print(SEP)

    test_user  = "test_feedback_user_999"
    test_prods = ["PRD001","PRD006","PRD008"]
    actions    = ["view","click","save"]

    print("\n📝 Logging interactions…")
    for pid, action in zip(test_prods, actions):
        engine.log_interaction(test_user, pid, action, session_id="test_session")
        print(f"   Logged: {action} on {pid}")

    engine.log_interaction(test_user, "PRD008", "rate", rating=5.0)
    print("   Logged: explicit rating 5.0 on PRD008")

    df = engine.get_user_interactions(test_user)
    p1 = check(len(df) >= 4, f"≥4 interactions stored for this user (got {len(df)})")
    p2 = check("PRD008" in df["product_id"].values, "PRD008 in interaction history")
    p3 = check(5.0 in df["rating"].values, "Explicit rating 5.0 stored")

    # Profile persistence
    engine.upsert_user_profile(test_user, {"risk_profile":"moderate","age":30})
    profile = engine.get_user_profile(test_user)
    p4 = check(profile is not None, "Profile persisted to SQLite")
    p5 = check(profile.get("risk_profile") == "moderate", "Profile data correct")

    stats = engine.get_feedback_stats()
    p6 = check(stats["total_interactions"] >= 4, "Stats reflect logged interactions")

    passed = all([p1,p2,p3,p4,p5,p6])
    print(f"\n   {'✅ ALL PASSED' if passed else '❌ SOME FAILED'}")
    return passed


def test_macro_context():
    print(f"\n{SEP}")
    print("TEST SUITE 5 — Nigerian Macro Context Validation")
    print(SEP)

    macro = engine.macro
    ng = macro["ng_macro"]

    print(f"\n📊 Live macro values from engine:")
    print(f"   Regime:     {macro['regime']}")
    print(f"   MPR:        {ng['mpr_pct']}%")
    print(f"   Inflation:  {ng['inflation_pct']}%")
    print(f"   FX:         ₦{ng['fx_usd_ngn']}/USD")
    print(f"   Crisis yrs: {ng['historical_crises']}")

    p1 = check(macro["regime"] == "high_inflation",
               "Regime correctly classified as high_inflation (inflation > 20%)")
    p2 = check(ng["mpr_pct"] == 27.5, "CBN MPR is 27.5% (Q1 2025)")
    p3 = check(ng["inflation_pct"] > 20, f"Nigeria inflation > 20% (got {ng['inflation_pct']}%)")
    p4 = check(ng["fx_usd_ngn"] > 1000, f"NGN/USD > 1000 (got {ng['fx_usd_ngn']})")
    p5 = check(1992 in ng["historical_crises"], "1992 banking crisis in history (real data)")

    # Macro should boost USD products in high_inflation
    usd_adj   = engine.macro_adj[engine.products_df[engine.products_df["currency"]=="USD"].index.tolist()].mean()
    ngn_bonds = engine.macro_adj[engine.products_df[
        (engine.products_df["currency"]=="NGN") & (engine.products_df["tenor_days"]>1000)
    ].index.tolist()].mean() if len(engine.products_df[
        (engine.products_df["currency"]=="NGN") & (engine.products_df["tenor_days"]>1000)
    ]) > 0 else 0

    p6 = check(usd_adj > ngn_bonds,
               f"USD products macro-boosted over long-NGN ({usd_adj:.3f} > {ngn_bonds:.3f})")

    passed = all([p1,p2,p3,p4,p5,p6])
    print(f"\n   {'✅ ALL PASSED' if passed else '❌ SOME FAILED'}")
    return passed


if __name__ == "__main__":
    print("=" * 60)
    print("  Nigerian Financial Recommendation Engine — Test Suite")
    print("  Unseen Data Validation")
    print("=" * 60)

    results = {
        "Profile Recommendations": test_profile_recommendations(),
        "NLP Query Parsing":       test_nlp_queries(),
        "Portfolio Allocation":    test_portfolio_allocation(),
        "Feedback Loop":           test_feedback_loop(),
        "Macro Context":           test_macro_context(),
    }

    print(f"\n{'=' * 60}")
    print("FINAL RESULTS")
    print(f"{'=' * 60}")
    total = len(results)
    passed = sum(results.values())
    for suite, ok in results.items():
        print(f"  {'✅' if ok else '❌'}  {suite}")
    print(f"\n  {passed}/{total} test suites passed")
    print(f"{'=' * 60}")

    sys.exit(0 if passed == total else 1)
