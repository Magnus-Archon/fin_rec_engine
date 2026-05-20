"""Pydantic v2 schemas — Financial Recommendation Engine API."""

from pydantic import BaseModel, Field, field_validator
from typing import Optional, List, Literal, Any


# ── User Profile ──────────────────────────────────────────────────────────────

class UserProfileRequest(BaseModel):
    """Full user/organisation financial profile for generating recommendations."""

    # Identity
    user_id:    Optional[str]  = Field(None,  description="Existing user ID (for feedback-loop personalisation)")
    user_type:  Literal["individual","sme","corporate","institutional"] = "individual"

    # Demographics
    age:               Optional[int]   = Field(None, ge=18, le=100, example=32)
    formal_sector:     bool            = Field(False, description="Formally employed (PAYE)")
    is_business_owner: bool            = Field(False)
    is_diaspora:       bool            = Field(False, description="Nigerian living abroad")

    # Financial standing
    income_level: Literal["lower","lower_middle","middle","upper_middle","high","ultra_high"] = "middle"
    monthly_investable_ngn: float = Field(50000, ge=0, description="Monthly amount available to invest (₦)")
    has_pension:   bool  = Field(False)
    fx_sensitive:  bool  = Field(False, description="Concerned about naira depreciation?")
    needs_liquidity: bool = Field(False, description="Needs access to funds within 3 months?")

    # Risk & goals
    risk_profile: Literal["conservative","moderate","aggressive"] = "moderate"
    goals: List[str] = Field(
        default_factory=list,
        example=["wealth_building","fx_hedge","emergency_fund"],
        description="One or more from: capital_preservation, emergency_fund, short_term_savings, "
                    "medium_term_savings, long_term_savings, retirement, wealth_building, high_growth, "
                    "fx_hedge, dividend_income, business_growth, working_capital, impact_investing, "
                    "portfolio_diversification, tax_efficiency, goal_based_saving, passive_income, "
                    "real_estate_exposure, yield_enhancement, liquidity_management, wealth_preservation"
    )
    investment_horizons: List[Literal["short_term","medium_term","long_term"]] = Field(
        default_factory=lambda: ["medium_term"]
    )

    # Options
    top_n:               int   = Field(5, ge=1, le=20)
    exclude_categories:  List[str] = Field(default_factory=list, description="Categories to exclude e.g. ['credit','alternative']")


class QuickProfileRequest(BaseModel):
    """Minimal profile for quick recommendations (onboarding flow)."""
    risk_profile:           Literal["conservative","moderate","aggressive"] = "moderate"
    monthly_investable_ngn: float = Field(50000, ge=0)
    goals:                  List[str] = Field(default_factory=lambda: ["wealth_building"])
    fx_sensitive:           bool  = False
    income_level:           Literal["lower","lower_middle","middle","upper_middle","high","ultra_high"] = "middle"
    top_n:                  int   = Field(5, ge=1, le=10)


# ── Feedback ─────────────────────────────────────────────────────────────────

class InteractionRequest(BaseModel):
    user_id:    str
    product_id: str
    action:     Literal["view","click","save","apply","reject"]
    rating:     Optional[float] = Field(None, ge=1.0, le=5.0, description="Explicit rating 1-5")
    session_id: Optional[str]   = None


class RatingRequest(BaseModel):
    user_id:    str
    product_id: str
    rating:     float = Field(..., ge=1.0, le=5.0)
    session_id: Optional[str] = None


# ── Portfolio ─────────────────────────────────────────────────────────────────

class PortfolioAllocationRequest(BaseModel):
    """Request a recommended portfolio allocation."""
    user_id:               Optional[str] = None
    risk_profile:          Literal["conservative","moderate","aggressive"] = "moderate"
    total_investable_ngn:  float = Field(..., ge=10000, description="Total amount to allocate (₦)")
    goals:                 List[str] = Field(default_factory=lambda: ["wealth_building","fx_hedge"])
    income_level:          Literal["lower","lower_middle","middle","upper_middle","high","ultra_high"] = "middle"
    fx_sensitive:          bool = False
    include_alternatives:  bool = False


# ── Chat / NLP ────────────────────────────────────────────────────────────────

class NLPQueryRequest(BaseModel):
    """Natural language financial query → structured recommendation."""
    query:   str = Field(..., min_length=5, example="I want to protect my savings from naira depreciation with low risk")
    user_id: Optional[str] = None
    top_n:   int = Field(5, ge=1, le=10)


# ── Response Models ───────────────────────────────────────────────────────────

class MacroContext(BaseModel):
    regime:        str
    mpr_pct:       float
    inflation_pct: float
    fx_usd_ngn:    float
    equity_ytd:    float


class ProductRecommendation(BaseModel):
    product_id:                 str
    name:                       str
    category:                   str
    sub_category:               str
    issuer:                     str
    currency:                   str
    min_investment_ngn:         float
    expected_return_pct_annual: float
    risk_level:                 str
    risk_score:                 int
    liquidity:                  str
    regulated:                  bool
    tax_exempt:                 bool
    tenor_days:                 int
    nigerian_context:           str
    tags:                       List[str]
    score:                      float
    score_breakdown:            dict
    why_recommended:            List[str]
    similar_products:           List[dict]


class RecommendationResponse(BaseModel):
    session_id:      str
    user_id:         Optional[str]
    top_n:           int
    macro_context:   dict
    model_blend:     dict
    recommendations: List[dict]


class PortfolioAllocation(BaseModel):
    total_investable_ngn: float
    allocations: List[dict]
    expected_blended_return_pct: float
    risk_summary: str
    macro_note: str
