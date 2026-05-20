import { useState, useCallback } from "react";

// ── Inline API (connects to FastAPI backend) ─────────────────────────────────────────────────
const API = "http://localhost:8001";

const GOALS = [
  { id:"wealth_building",         label:"Wealth Building",      icon:"📈" },
  { id:"fx_hedge",                label:"FX / Dollar Hedge",    icon:"💵" },
  { id:"emergency_fund",          label:"Emergency Fund",       icon:"🛡️" },
  { id:"retirement",              label:"Retirement",           icon:"🏖️" },
  { id:"short_term_savings",      label:"Short-Term Savings",   icon:"💰" },
  { id:"capital_preservation",    label:"Capital Preservation", icon:"🔒" },
  { id:"dividend_income",         label:"Dividend Income",      icon:"💸" },
  { id:"business_growth",         label:"Business Growth",      icon:"🏢" },
  { id:"real_estate_exposure",    label:"Real Estate",          icon:"🏠" },
  { id:"impact_investing",        label:"Impact Investing",     icon:"🌱" },
  { id:"portfolio_diversification",label:"Diversification",     icon:"⚖️" },
  { id:"high_growth",             label:"High Growth",          icon:"🚀" },
];

const RISK_OPTIONS = [
  { id:"conservative", label:"Conservative",  desc:"Capital protection first. T-bills, MMF, bonds.",   icon:"🛡️", color:"#10B981" },
  { id:"moderate",     label:"Moderate",      desc:"Balanced growth and safety. Mix of assets.",       icon:"⚖️", color:"#3B82F6" },
  { id:"aggressive",   label:"Aggressive",    desc:"Maximum returns. Equities, alternatives, VC.",     icon:"🚀", color:"#EF4444" },
];

const INCOME_OPTIONS = [
  { id:"lower",        label:"< ₦50K/mo"   },
  { id:"lower_middle", label:"₦50K–150K/mo"},
  { id:"middle",       label:"₦150K–500K/mo"},
  { id:"upper_middle", label:"₦500K–2M/mo" },
  { id:"high",         label:"₦2M–10M/mo"  },
  { id:"ultra_high",   label:"> ₦10M/mo"   },
];

const RISK_COLORS = {
  very_low:"#10B981", low:"#34D399", medium:"#F59E0B",
  medium_high:"#F97316", high:"#EF4444", very_high:"#991B1B"
};

const CAT_ICONS = {
  fixed_income:"📋", equity:"📊", fund:"🏦", real_estate:"🏠",
  alternative:"⚡", savings:"💰", retirement:"🏖️", credit:"💳"
};

// ── Dummy recommendation data (falls back when API not running) ───────────────
const FALLBACK_RECOMMENDATIONS = [
  { product_id:"PRD008", name:"Dollar Savings Account (Domiciliary)", category:"savings",
    currency:"USD", risk_level:"low", risk_score:2, expected_return_pct_annual:2.5,
    liquidity:"very_high", regulated:true, tax_exempt:false, min_investment_ngn:0,
    nigerian_context:"Essential for naira depreciation hedge. NGN/USD at ₦1,580+.",
    score:100, score_breakdown:{content_score:95, macro_adjustment:5, collab_score:null},
    why_recommended:["✅ USD-denominated — protects against naira depreciation","✅ High liquidity","🛡️ Regulated by CBN"],
    similar_products:[], tags:["usd","fx-hedge","savings"] },
  { product_id:"PRD001", name:"CBN Treasury Bills (91-day)", category:"fixed_income",
    currency:"NGN", risk_level:"very_low", risk_score:1, expected_return_pct_annual:22.5,
    liquidity:"high", regulated:true, tax_exempt:true, min_investment_ngn:50000,
    nigerian_context:"Benchmark risk-free instrument. Tracks CBN MPR 27.5%.",
    score:88, score_breakdown:{content_score:80, macro_adjustment:8, collab_score:null},
    why_recommended:["✅ Very low risk","💰 Expected return: 22.5% p.a.","💡 Tax-exempt returns","📊 Macro boost: favoured in high-inflation regime"],
    similar_products:[], tags:["government","liquid","naira"] },
  { product_id:"PRD006", name:"Money Market Fund (Naira)", category:"fund",
    currency:"NGN", risk_level:"very_low", risk_score:1, expected_return_pct_annual:21.0,
    liquidity:"very_high", regulated:true, tax_exempt:false, min_investment_ngn:1000,
    nigerian_context:"ARM, Stanbic IBTC, Chapel Hill. Daily liquidity. Beats bank savings.",
    score:82, score_breakdown:{content_score:75, macro_adjustment:7, collab_score:null},
    why_recommended:["✅ Inflation-beating returns vs bank savings (3-5%)","✅ Very accessible — starts from ₦1,000","✅ High liquidity"],
    similar_products:[], tags:["liquid","naira","daily-access"] },
  { product_id:"PRD004", name:"NGX Equities — Blue Chip", category:"equity",
    currency:"NGN", risk_level:"medium", risk_score:3, expected_return_pct_annual:32.0,
    liquidity:"high", regulated:true, tax_exempt:false, min_investment_ngn:10000,
    nigerian_context:"NGX ASI returned 37.65% in 2023. Dangote, GTCO, MTN Nigeria.",
    score:74, score_breakdown:{content_score:70, macro_adjustment:4, collab_score:null},
    why_recommended:["✅ Long-term growth potential","💰 Expected return: 32.0% p.a.","✅ Dividend income from blue-chip companies"],
    similar_products:[], tags:["equity","ngx","stocks","growth"] },
  { product_id:"PRD012", name:"Balanced Mutual Fund", category:"fund",
    currency:"NGN", risk_level:"medium", risk_score:3, expected_return_pct_annual:26.0,
    liquidity:"high", regulated:true, tax_exempt:false, min_investment_ngn:5000,
    nigerian_context:"ARM, Stanbic IBTC, Coronation. Mix of equities and fixed income.",
    score:68, score_breakdown:{content_score:65, macro_adjustment:3, collab_score:null},
    why_recommended:["✅ Diversified exposure","✅ SEC-regulated","💰 Expected return: 26.0% p.a."],
    similar_products:[], tags:["fund","balanced","diversified"] },
];

const FALLBACK_MACRO = {
  regime:"high_inflation", mpr_pct:27.5, inflation_pct:24.48,
  fx_usd_ngn:1580, equity_ytd:4.0
};

// ── Helpers ───────────────────────────────────────────────────────────────────
const fmt = (n) => n >= 1e6 ? `₦${(n/1e6).toFixed(1)}M` : n >= 1e3 ? `₦${(n/1e3).toFixed(0)}K` : `₦${n}`;

// ── Components ────────────────────────────────────────────────────────────────

const ScoreBar = ({ score, color="#00C48C" }) => (
  <div style={{display:"flex",alignItems:"center",gap:8}}>
    <div style={{flex:1,height:6,background:"#1F2937",borderRadius:3,overflow:"hidden"}}>
      <div style={{width:`${score}%`,height:"100%",background:color,borderRadius:3,
        transition:"width 0.8s ease"}}/>
    </div>
    <span style={{fontSize:12,fontWeight:700,color,fontFamily:"monospace",minWidth:36}}>{score}%</span>
  </div>
);

const RiskBadge = ({ level }) => (
  <span style={{fontSize:11,padding:"2px 8px",borderRadius:99,fontWeight:600,
    background:`${RISK_COLORS[level]||"#6B7280"}22`,
    color: RISK_COLORS[level]||"#9CA3AF",
    border:`1px solid ${RISK_COLORS[level]||"#6B7280"}55`}}>
    {level?.replace(/_/g," ")}
  </span>
);

const Tag = ({ t }) => (
  <span style={{fontSize:10,padding:"2px 6px",borderRadius:4,
    background:"#1F2937",color:"#6B7280",marginRight:3,marginBottom:3,display:"inline-block"}}>
    {t}
  </span>
);

const MacroBanner = ({ macro }) => (
  <div style={{padding:"10px 20px",background:"linear-gradient(90deg,#0F2027,#203A43,#2C5364)",
    borderBottom:"1px solid #1F2937",display:"flex",gap:24,alignItems:"center",flexWrap:"wrap"}}>
    <span style={{fontSize:11,color:"#6B7280",fontWeight:600,textTransform:"uppercase"}}>Live Macro</span>
    {[
      ["CBN MPR", `${macro.mpr_pct}%`, "#F59E0B"],
      ["Inflation", `${macro.inflation_pct}%`, "#EF4444"],
      ["NGN/USD", `₦${macro.fx_usd_ngn}`, "#60A5FA"],
      ["NGX YTD", `${macro.equity_ytd}%`, "#34D399"],
      ["Regime", macro.regime?.replace("_"," ").toUpperCase(), "#A78BFA"],
    ].map(([l,v,c])=>(
      <div key={l} style={{display:"flex",gap:4,alignItems:"baseline"}}>
        <span style={{fontSize:10,color:"#6B7280"}}>{l}</span>
        <span style={{fontSize:13,fontWeight:700,color:c,fontFamily:"monospace"}}>{v}</span>
      </div>
    ))}
  </div>
);

const ProductCard = ({ rec, onFeedback }) => {
  const [expanded, setExpanded] = useState(false);
  const [rated, setRated] = useState(null);
  const cat = rec.category;

  return (
    <div style={{borderRadius:12,border:"1px solid #1F2937",background:"#0D1424",
      marginBottom:12,overflow:"hidden",transition:"border-color 0.2s",
      borderColor: rec.score >= 85 ? "#00C48C44" : "#1F2937"}}>
      {/* Header */}
      <div style={{padding:"16px 20px",display:"flex",gap:16,alignItems:"flex-start"}}>
        {/* Score ring */}
        <div style={{flexShrink:0,textAlign:"center"}}>
          <div style={{width:56,height:56,borderRadius:"50%",
            background:`conic-gradient(#00C48C ${rec.score*3.6}deg, #1F2937 0deg)`,
            display:"flex",alignItems:"center",justifyContent:"center"}}>
            <div style={{width:44,height:44,borderRadius:"50%",background:"#0D1424",
              display:"flex",alignItems:"center",justifyContent:"center",
              fontSize:12,fontWeight:800,color:"#00C48C",fontFamily:"monospace"}}>
              {rec.score}
            </div>
          </div>
          <div style={{fontSize:10,color:"#4B5563",marginTop:3}}>{CAT_ICONS[cat]} {cat?.replace("_"," ")}</div>
        </div>

        {/* Main info */}
        <div style={{flex:1}}>
          <div style={{display:"flex",justifyContent:"space-between",alignItems:"flex-start",flexWrap:"wrap",gap:4}}>
            <div style={{fontWeight:700,fontSize:15,color:"#F9FAFB"}}>{rec.name}</div>
            <div style={{display:"flex",gap:6,alignItems:"center"}}>
              {rec.currency === "USD" && (
                <span style={{fontSize:11,padding:"2px 6px",borderRadius:4,
                  background:"#1D4ED822",color:"#60A5FA",border:"1px solid #1D4ED844",fontWeight:600}}>USD</span>
              )}
              <RiskBadge level={rec.risk_level}/>
            </div>
          </div>
          <div style={{fontSize:12,color:"#6B7280",marginTop:2}}>{rec.issuer}</div>

          {/* Key metrics */}
          <div style={{display:"flex",gap:16,marginTop:10,flexWrap:"wrap"}}>
            {[
              ["Return", `${rec.expected_return_pct_annual > 0 ? "+" : ""}${rec.expected_return_pct_annual}% p.a.`,
               rec.expected_return_pct_annual > 20 ? "#00C48C" : "#F59E0B"],
              ["Liquidity", rec.liquidity?.replace("_"," "), "#60A5FA"],
              ["Min. Invest", rec.min_investment_ngn === 0 ? "Free" : fmt(rec.min_investment_ngn), "#A78BFA"],
              rec.tax_exempt && ["Tax", "Exempt 💡", "#34D399"],
            ].filter(Boolean).map(([l,v,c])=>(
              <div key={l}>
                <div style={{fontSize:10,color:"#6B7280"}}>{l}</div>
                <div style={{fontSize:13,fontWeight:700,color:c}}>{v}</div>
              </div>
            ))}
          </div>

          {/* Score bar */}
          <div style={{marginTop:10}}>
            <ScoreBar score={rec.score}/>
          </div>
        </div>
      </div>

      {/* Why recommended */}
      <div style={{padding:"10px 20px",borderTop:"1px solid #1F2937",background:"#0A0F1E"}}>
        {rec.why_recommended?.slice(0,3).map((r,i)=>(
          <div key={i} style={{fontSize:12,color:"#9CA3AF",marginBottom:3}}>{r}</div>
        ))}
      </div>

      {/* Expand / tags / feedback */}
      <div style={{padding:"10px 20px",borderTop:"1px solid #111827",display:"flex",
        justifyContent:"space-between",alignItems:"center",flexWrap:"wrap",gap:8}}>
        <div>{rec.tags?.map(t=><Tag key={t} t={t}/>)}</div>
        <div style={{display:"flex",gap:6,alignItems:"center"}}>
          {/* Star rating */}
          {!rated ? (
            <div style={{display:"flex",gap:2}}>
              {[1,2,3,4,5].map(s=>(
                <button key={s} onClick={()=>{setRated(s);onFeedback&&onFeedback(rec.product_id,"rate",s);}}
                  style={{background:"none",border:"none",cursor:"pointer",fontSize:14,color:"#374151",
                    transition:"color 0.1s"}}
                  onMouseEnter={e=>e.target.style.color="#F59E0B"}
                  onMouseLeave={e=>e.target.style.color="#374151"}>★</button>
              ))}
            </div>
          ) : (
            <span style={{fontSize:12,color:"#F59E0B"}}>{"★".repeat(rated)} Rated</span>
          )}
          <button onClick={()=>setExpanded(!expanded)}
            style={{padding:"4px 12px",background:"transparent",border:"1px solid #1F2937",
              borderRadius:6,color:"#9CA3AF",fontSize:12,cursor:"pointer"}}>
            {expanded ? "Less ▲" : "Detail ▼"}
          </button>
        </div>
      </div>

      {/* Expanded detail */}
      {expanded && (
        <div style={{padding:"16px 20px",borderTop:"1px solid #1F2937",background:"#070C18"}}>
          <div style={{fontSize:12,color:"#9CA3AF",marginBottom:12,lineHeight:1.6}}>{rec.nigerian_context}</div>

          <div style={{fontSize:11,color:"#6B7280",fontWeight:600,marginBottom:6,textTransform:"uppercase"}}>Score Breakdown</div>
          <div style={{display:"flex",gap:12,flexWrap:"wrap",marginBottom:12}}>
            {[
              ["Content Model", rec.score_breakdown?.content_score],
              ["Macro Adjust", rec.score_breakdown?.macro_adjustment],
              ["Collab Filter", rec.score_breakdown?.collab_score ?? "N/A"],
            ].map(([l,v])=>(
              <div key={l} style={{padding:"8px 12px",background:"#0D1424",borderRadius:8,border:"1px solid #1F2937"}}>
                <div style={{fontSize:10,color:"#6B7280"}}>{l}</div>
                <div style={{fontSize:15,fontWeight:700,color:"#00C48C",fontFamily:"monospace"}}>{v}{typeof v==="number" ? "%" : ""}</div>
              </div>
            ))}
          </div>

          {rec.similar_products?.length > 0 && (
            <>
              <div style={{fontSize:11,color:"#6B7280",fontWeight:600,marginBottom:6,textTransform:"uppercase"}}>Similar Products</div>
              <div style={{display:"flex",gap:8,flexWrap:"wrap"}}>
                {rec.similar_products.map(sp=>(
                  <div key={sp.product_id} style={{padding:"6px 10px",background:"#0D1424",
                    border:"1px solid #1F2937",borderRadius:8,fontSize:11,color:"#9CA3AF"}}>
                    {sp.name} — {sp.similarity ? `${(sp.similarity*100).toFixed(0)}% similar` : ""}
                  </div>
                ))}
              </div>
            </>
          )}
        </div>
      )}
    </div>
  );
};

// ── Main App ─────────────────────────────────────────────────────────────────

export default function App() {
  const [tab, setTab]           = useState("profile");  // profile | nlp | portfolio
  const [loading, setLoading]   = useState(false);
  const [results, setResults]   = useState(null);
  const [macro, setMacro]       = useState(FALLBACK_MACRO);
  const [userId]                = useState(() => `user_${Math.random().toString(36).slice(2,8)}`);

  // Profile form state
  const [riskProfile, setRiskProfile]   = useState("moderate");
  const [incomeLevel, setIncomeLevel]   = useState("middle");
  const [selectedGoals, setGoals]       = useState(["wealth_building","fx_hedge"]);
  const [monthly, setMonthly]           = useState(150000);
  const [horizons, setHorizons]         = useState(["medium_term"]);
  const [fxSensitive, setFxSensitive]   = useState(false);
  const [needsLiquidity, setNeedsLiq]   = useState(false);
  const [isBusiness, setIsBusiness]     = useState(false);
  const [isDiaspora, setIsDiaspora]     = useState(false);
  const [hasPension, setHasPension]     = useState(false);
  const [formalSector, setFormalSector] = useState(false);
  const [age, setAge]                   = useState(32);
  const [topN]                          = useState(6);

  // NLP
  const [nlpQuery, setNlpQuery] = useState("");
  const [parsedProfile, setParsedProfile] = useState(null);

  // Portfolio
  const [portAmount, setPortAmount] = useState(2000000);
  const [portRisk, setPortRisk]     = useState("moderate");
  const [portGoals, setPortGoals]   = useState(["wealth_building","fx_hedge"]);
  const [includeAlts, setIncludeAlts] = useState(false);

  const toggleGoal = (g) => setGoals(gs => gs.includes(g) ? gs.filter(x=>x!==g) : [...gs,g]);
  const toggleHorizon = (h) => setHorizons(hs => hs.includes(h) ? hs.filter(x=>x!==h) : [...hs,h]);

  const callAPI = useCallback(async (endpoint, body) => {
    try {
      const res = await fetch(`${API}${endpoint}`, {
        method:"POST", headers:{"Content-Type":"application/json"},
        body: JSON.stringify(body)
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return await res.json();
    } catch (e) {
      console.warn("API unavailable, using fallback data:", e.message);
      return null;
    }
  }, []);

  const handleRecommend = async () => {
    setLoading(true); setResults(null);
    const body = {
      user_id: userId, risk_profile: riskProfile, income_level: incomeLevel,
      monthly_investable_ngn: monthly, goals: selectedGoals,
      investment_horizons: horizons, fx_sensitive: fxSensitive,
      needs_liquidity: needsLiquidity, is_business_owner: isBusiness,
      is_diaspora: isDiaspora, has_pension: hasPension,
      formal_sector: formalSector, age, top_n: topN, user_type: isBusiness ? "sme" : "individual",
    };
    const data = await callAPI("/recommend", body);
    setResults(data || { recommendations: FALLBACK_RECOMMENDATIONS, macro_context: FALLBACK_MACRO,
      model_blend:{content_based:"55%",macro_context:"25%",collaborative:"0% (insufficient data)",user_interactions:0},
      session_id:"offline", user_id: userId });
    if (data?.macro_context) setMacro(data.macro_context);
    setLoading(false);
  };

  const handleNLP = async () => {
    if (!nlpQuery.trim()) return;
    setLoading(true); setResults(null);
    const data = await callAPI("/recommend/nlp", { query: nlpQuery, user_id: userId, top_n: topN });
    if (data) {
      setResults(data);
      setParsedProfile(data.parsed_profile);
      if (data.macro_context) setMacro(data.macro_context);
    } else {
      setResults({ recommendations: FALLBACK_RECOMMENDATIONS, macro_context: FALLBACK_MACRO,
        model_blend:{}, session_id:"offline", user_id: userId });
    }
    setLoading(false);
  };

  const handlePortfolio = async () => {
    setLoading(true); setResults(null);
    const data = await callAPI("/portfolio/allocate", {
      user_id: userId, risk_profile: portRisk, total_investable_ngn: portAmount,
      goals: portGoals, income_level: incomeLevel, fx_sensitive: fxSensitive,
      include_alternatives: includeAlts,
    });
    setResults(data ? { ...data, _type: "portfolio" } :
      { _type:"portfolio",
        total_investable_ngn: portAmount,
        expected_blended_return_pct: 19.5,
        risk_summary:"Balanced portfolio for moderate risk profile.",
        macro_note:`Optimised for Nigeria's high-inflation environment. CBN MPR 27.5%, Inflation 24.48%, FX ₦1,580/USD.`,
        allocations:[
          {category:"fixed_income",product_name:"CBN Treasury Bills (91-day)",currency:"NGN",allocation_pct:35,allocation_ngn:portAmount*0.35,expected_return_pct:22.5,risk_level:"very_low",rationale:"✅ Risk-free naira return beating savings rate"},
          {category:"savings",product_name:"Dollar Savings Account",currency:"USD",allocation_pct:25,allocation_ngn:portAmount*0.25,expected_return_pct:2.5,risk_level:"low",rationale:"✅ FX hedge against naira depreciation"},
          {category:"equity",product_name:"NGX Equities — Blue Chip",currency:"NGN",allocation_pct:20,allocation_ngn:portAmount*0.20,expected_return_pct:32.0,risk_level:"medium",rationale:"✅ Long-term equity growth on NGX"},
          {category:"fund",product_name:"Money Market Fund",currency:"NGN",allocation_pct:20,allocation_ngn:portAmount*0.20,expected_return_pct:21.0,risk_level:"very_low",rationale:"✅ Liquid buffer for emergency access"},
        ]
      });
    setLoading(false);
  };

  const handleFeedback = async (productId, action, rating) => {
    await callAPI("/feedback" + (action==="rate" ? "/rate" : ""), {
      user_id: userId, product_id: productId,
      action, rating, session_id: results?.session_id
    });
  };

  const s = {
    root:{minHeight:"100vh",background:"#070C18",color:"#F9FAFB",
      fontFamily:"'Inter',system-ui,sans-serif"},
    header:{padding:"20px 28px",borderBottom:"1px solid #111827",
      display:"flex",justifyContent:"space-between",alignItems:"center",
      background:"rgba(7,12,24,0.9)",backdropFilter:"blur(12px)",
      position:"sticky",top:0,zIndex:50},
    nav:{display:"flex",gap:6},
    navBtn:(a)=>({padding:"8px 18px",borderRadius:8,border:"none",cursor:"pointer",
      fontWeight:600,fontSize:13,transition:"all 0.2s",
      background: a?"#00C48C":"transparent",
      color: a?"#070C18":"#6B7280",
      outline: a?"none":"1px solid #1F2937"}),
    body:{display:"grid",gridTemplateColumns:"340px 1fr",minHeight:"calc(100vh - 120px)"},
    sidebar:{borderRight:"1px solid #111827",padding:20,overflowY:"auto"},
    main:{padding:24,overflowY:"auto"},
    label:{fontSize:11,color:"#6B7280",fontWeight:600,textTransform:"uppercase",
      letterSpacing:0.8,marginBottom:6,marginTop:14,display:"block"},
    input:{width:"100%",padding:"9px 13px",background:"#111827",border:"1px solid #1F2937",
      borderRadius:8,color:"#F9FAFB",fontSize:14,boxSizing:"border-box",outline:"none"},
    select:{width:"100%",padding:"9px 13px",background:"#111827",border:"1px solid #1F2937",
      borderRadius:8,color:"#F9FAFB",fontSize:14,boxSizing:"border-box"},
    btn:{padding:"11px 20px",background:"#00C48C",color:"#070C18",border:"none",
      borderRadius:8,fontWeight:700,fontSize:14,cursor:"pointer",width:"100%",marginTop:14},
    toggle:(on)=>({padding:"6px 12px",borderRadius:6,border:"none",cursor:"pointer",
      fontSize:12,fontWeight:600,background:on?"#00C48C22":"#111827",
      color:on?"#00C48C":"#6B7280",outline:`1px solid ${on?"#00C48C44":"#1F2937"}`}),
  };

  return (
    <div style={s.root}>
      {/* Header */}
      <div style={s.header}>
        <div style={{display:"flex",alignItems:"center",gap:10}}>
          <div style={{fontSize:22,fontWeight:800}}>
            🇳🇬 <span style={{color:"#00C48C"}}>FinRec</span>
            <span style={{color:"#F9FAFB"}}>.ng</span>
          </div>
          <span style={{fontSize:11,color:"#4B5563",padding:"2px 8px",
            borderRadius:4,border:"1px solid #1F2937"}}>AI · Multimodel</span>
        </div>
        <div style={s.nav}>
          {[["profile","🎯 Profile"],["nlp","💬 Ask AI"],["portfolio","📊 Portfolio"]].map(([k,v])=>(
            <button key={k} style={s.navBtn(tab===k)} onClick={()=>{setTab(k);setResults(null)}}>{v}</button>
          ))}
        </div>
        <div style={{fontSize:12,color:"#4B5563"}}>User: <span style={{color:"#6B7280"}}>{userId}</span></div>
      </div>

      {/* Macro Banner */}
      <MacroBanner macro={macro}/>

      <div style={s.body}>
        {/* Sidebar */}
        <div style={s.sidebar}>

          {/* ── Profile Tab ── */}
          {tab === "profile" && (
            <>
              <div style={{fontWeight:700,fontSize:15,marginBottom:4}}>Your Financial Profile</div>
              <div style={{fontSize:12,color:"#6B7280",marginBottom:14}}>Fill in your details for personalised Nigerian product recommendations.</div>

              {/* Risk */}
              <span style={s.label}>Risk Profile</span>
              <div style={{display:"flex",gap:6,flexDirection:"column"}}>
                {RISK_OPTIONS.map(r=>(
                  <div key={r.id} onClick={()=>setRiskProfile(r.id)}
                    style={{padding:"10px 12px",borderRadius:8,cursor:"pointer",
                      border:`1px solid ${riskProfile===r.id?r.color+"66":"#1F2937"}`,
                      background:riskProfile===r.id?r.color+"11":"transparent",transition:"all 0.15s"}}>
                    <div style={{fontWeight:600,fontSize:13,color:riskProfile===r.id?r.color:"#F9FAFB"}}>
                      {r.icon} {r.label}
                    </div>
                    <div style={{fontSize:11,color:"#6B7280",marginTop:2}}>{r.desc}</div>
                  </div>
                ))}
              </div>

              {/* Income */}
              <span style={s.label}>Income Level</span>
              <select style={s.select} value={incomeLevel} onChange={e=>setIncomeLevel(e.target.value)}>
                {INCOME_OPTIONS.map(o=><option key={o.id} value={o.id}>{o.label}</option>)}
              </select>

              {/* Monthly investable */}
              <span style={s.label}>Monthly Investable (₦)</span>
              <input style={s.input} type="number" value={monthly}
                onChange={e=>setMonthly(Number(e.target.value))} placeholder="e.g. 150000"/>

              {/* Age */}
              <span style={s.label}>Age</span>
              <input style={s.input} type="number" value={age} min={18} max={80}
                onChange={e=>setAge(Number(e.target.value))}/>

              {/* Goals */}
              <span style={s.label}>Investment Goals</span>
              <div style={{display:"flex",flexWrap:"wrap",gap:5}}>
                {GOALS.map(g=>(
                  <button key={g.id} onClick={()=>toggleGoal(g.id)}
                    style={s.toggle(selectedGoals.includes(g.id))}>
                    {g.icon} {g.label}
                  </button>
                ))}
              </div>

              {/* Horizons */}
              <span style={s.label}>Investment Horizon</span>
              <div style={{display:"flex",gap:6}}>
                {[["short_term","Short"],["medium_term","Medium"],["long_term","Long"]].map(([k,v])=>(
                  <button key={k} onClick={()=>toggleHorizon(k)} style={s.toggle(horizons.includes(k))}>{v}</button>
                ))}
              </div>

              {/* Flags */}
              <span style={s.label}>Your Situation</span>
              <div style={{display:"flex",flexWrap:"wrap",gap:5}}>
                {[
                  ["💵 FX Sensitive",fxSensitive,setFxSensitive],
                  ["💧 Needs Liquidity",needsLiquidity,setNeedsLiq],
                  ["🏢 Business Owner",isBusiness,setIsBusiness],
                  ["✈️ Diaspora",isDiaspora,setIsDiaspora],
                  ["🏖️ Has Pension",hasPension,setHasPension],
                  ["👔 Formal Sector",formalSector,setFormalSector],
                ].map(([l,v,setVal])=>(
                  <button key={l} onClick={()=>setVal(!v)} style={{...s.toggle(v),padding:"6px 10px",fontSize:11}}>
                    {l}
                  </button>
                ))}
              </div>

              <button style={s.btn} onClick={handleRecommend} disabled={loading}>
                {loading ? "Analysing…" : "🔍 Get Recommendations"}
              </button>
            </>
          )}

          {/* ── NLP Tab ── */}
          {tab === "nlp" && (
            <>
              <div style={{fontWeight:700,fontSize:15,marginBottom:4}}>Ask in Plain English</div>
              <div style={{fontSize:12,color:"#6B7280",marginBottom:14}}>
                Describe your financial situation or goal — the AI will figure out your profile.
              </div>

              <textarea
                value={nlpQuery}
                onChange={e=>setNlpQuery(e.target.value)}
                placeholder={"Examples:\n• I want to protect my money from naira devaluation with low risk\n• I'm an SME in Lagos, I need working capital and want to grow\n• I'm in the diaspora and want to invest back home safely\n• I have ₦2M and want maximum returns, I can take high risk\n• I want to save for retirement while hedging against FX"}
                style={{width:"100%",minHeight:160,padding:"12px",background:"#111827",
                  border:"1px solid #1F2937",borderRadius:8,color:"#F9FAFB",fontSize:13,
                  lineHeight:1.6,resize:"vertical",boxSizing:"border-box",fontFamily:"inherit"}}
              />

              <button style={s.btn} onClick={handleNLP} disabled={loading || !nlpQuery.trim()}>
                {loading ? "Parsing…" : "✨ Get AI Recommendations"}
              </button>

              {parsedProfile && (
                <div style={{marginTop:14,padding:12,background:"#111827",borderRadius:8,
                  border:"1px solid #1F2937"}}>
                  <div style={{fontSize:11,color:"#6B7280",fontWeight:600,marginBottom:6}}>PARSED PROFILE</div>
                  {Object.entries(parsedProfile)
                    .filter(([k,v])=>v!==null&&v!==false&&v!==0&&k!=="age")
                    .slice(0,8)
                    .map(([k,v])=>(
                      <div key={k} style={{fontSize:11,color:"#9CA3AF",marginBottom:2}}>
                        <span style={{color:"#4B5563"}}>{k.replace(/_/g," ")}: </span>
                        <span style={{color:"#00C48C"}}>{Array.isArray(v)?v.join(", "):String(v)}</span>
                      </div>
                  ))}
                </div>
              )}

              {/* Starter prompts */}
              <div style={{marginTop:14}}>
                <div style={{fontSize:11,color:"#4B5563",marginBottom:6}}>QUICK PROMPTS</div>
                {[
                  "Protect savings from naira depreciation, low risk",
                  "SME owner, need working capital and growth",
                  "Diaspora, want to invest back in Nigeria safely",
                  "Maximum returns, high risk tolerance, ₦5 million",
                ].map(p=>(
                  <div key={p} onClick={()=>setNlpQuery(p)}
                    style={{fontSize:12,color:"#6B7280",padding:"6px 10px",borderRadius:6,
                      border:"1px solid #1F2937",marginBottom:5,cursor:"pointer",
                      background:"#0D1424",transition:"border-color 0.15s"}}
                    onMouseEnter={e=>e.currentTarget.style.borderColor="#00C48C55"}
                    onMouseLeave={e=>e.currentTarget.style.borderColor="#1F2937"}>
                    "{p}"
                  </div>
                ))}
              </div>
            </>
          )}

          {/* ── Portfolio Tab ── */}
          {tab === "portfolio" && (
            <>
              <div style={{fontWeight:700,fontSize:15,marginBottom:4}}>Portfolio Allocator</div>
              <div style={{fontSize:12,color:"#6B7280",marginBottom:14}}>
                Enter total investable amount — get a concrete multi-product allocation.
              </div>

              <span style={s.label}>Total Amount to Invest (₦)</span>
              <input style={s.input} type="number" value={portAmount}
                onChange={e=>setPortAmount(Number(e.target.value))} placeholder="e.g. 2000000"/>
              <div style={{fontSize:11,color:"#4B5563",marginTop:3}}>{portAmount >= 1e6 ? `= ${fmt(portAmount)}` : ""}</div>

              <span style={s.label}>Risk Profile</span>
              {RISK_OPTIONS.map(r=>(
                <div key={r.id} onClick={()=>setPortRisk(r.id)}
                  style={{padding:"8px 12px",borderRadius:8,cursor:"pointer",marginBottom:4,
                    border:`1px solid ${portRisk===r.id?r.color+"66":"#1F2937"}`,
                    background:portRisk===r.id?r.color+"11":"transparent"}}>
                  <span style={{fontWeight:600,fontSize:12,color:portRisk===r.id?r.color:"#9CA3AF"}}>
                    {r.icon} {r.label}
                  </span>
                </div>
              ))}

              <span style={s.label}>Goals</span>
              <div style={{display:"flex",flexWrap:"wrap",gap:5}}>
                {GOALS.slice(0,8).map(g=>(
                  <button key={g.id} onClick={()=>setPortGoals(gs=>gs.includes(g.id)?gs.filter(x=>x!==g.id):[...gs,g.id])}
                    style={s.toggle(portGoals.includes(g.id))}>
                    {g.icon} {g.label}
                  </button>
                ))}
              </div>

              <div style={{marginTop:12,display:"flex",gap:8,alignItems:"center"}}>
                <button onClick={()=>setIncludeAlts(!includeAlts)}
                  style={s.toggle(includeAlts)}>⚡ Include Alternatives</button>
                <button onClick={()=>setFxSensitive(!fxSensitive)}
                  style={s.toggle(fxSensitive)}>💵 FX Hedge</button>
              </div>

              <button style={s.btn} onClick={handlePortfolio} disabled={loading}>
                {loading ? "Allocating…" : "📊 Build Portfolio"}
              </button>
            </>
          )}
        </div>

        {/* Main content */}
        <div style={s.main}>
          {/* No results */}
          {!results && !loading && (
            <div style={{textAlign:"center",paddingTop:80}}>
              <div style={{fontSize:64,marginBottom:16}}>🇳🇬</div>
              <div style={{fontSize:22,fontWeight:700,color:"#F9FAFB",marginBottom:8}}>
                Nigeria's AI Financial Advisor
              </div>
              <div style={{color:"#6B7280",fontSize:14,maxWidth:460,margin:"0 auto",lineHeight:1.7}}>
                Hybrid multimodel engine combining content-based filtering,
                real CBN/NBS macro signals, and collaborative filtering from user behaviour.
                20 real Nigerian financial products. Built for the ₦1,580/USD reality.
              </div>
              <div style={{display:"grid",gridTemplateColumns:"repeat(3,1fr)",gap:10,maxWidth:480,margin:"32px auto 0"}}>
                {[
                  ["55%","Content Model","Profile-product cosine similarity"],
                  ["25%","Macro Model","Real CBN/NBS/statsmodels signals"],
                  ["20%","Collab Filter","Grows from user interactions"],
                ].map(([w,t,d])=>(
                  <div key={t} style={{padding:14,background:"#0D1424",borderRadius:10,
                    border:"1px solid #1F2937",textAlign:"center"}}>
                    <div style={{fontSize:20,fontWeight:800,color:"#00C48C",fontFamily:"monospace"}}>{w}</div>
                    <div style={{fontWeight:600,fontSize:12,marginTop:4}}>{t}</div>
                    <div style={{fontSize:11,color:"#6B7280",marginTop:2}}>{d}</div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Loading */}
          {loading && (
            <div style={{textAlign:"center",paddingTop:100}}>
              <div style={{fontSize:32,marginBottom:12}}>⚙️</div>
              <div style={{color:"#00C48C",fontWeight:700}}>Running models…</div>
              <div style={{color:"#6B7280",fontSize:13,marginTop:4}}>Content-based + macro + collaborative filter</div>
            </div>
          )}

          {/* Portfolio result */}
          {results && results._type === "portfolio" && (
            <>
              <div style={{marginBottom:20}}>
                <div style={{fontSize:20,fontWeight:800,color:"#F9FAFB"}}>Portfolio Allocation</div>
                <div style={{fontSize:13,color:"#6B7280",marginTop:2}}>{fmt(results.total_investable_ngn)} across {results.allocations?.length} asset classes</div>
              </div>
              {/* Summary */}
              <div style={{display:"flex",gap:12,marginBottom:20,flexWrap:"wrap"}}>
                {[
                  ["Blended Return", `${results.expected_blended_return_pct}% p.a.`, "#00C48C"],
                  ["Allocations", results.allocations?.length, "#60A5FA"],
                  ["Macro Regime", macro.regime?.replace("_"," "), "#F59E0B"],
                ].map(([l,v,c])=>(
                  <div key={l} style={{padding:"14px 18px",background:"#0D1424",borderRadius:10,
                    border:"1px solid #1F2937",flex:1,minWidth:120}}>
                    <div style={{fontSize:11,color:"#6B7280"}}>{l}</div>
                    <div style={{fontSize:18,fontWeight:800,color:c,marginTop:2}}>{v}</div>
                  </div>
                ))}
              </div>
              {/* Allocations */}
              {results.allocations?.map((a,i)=>(
                <div key={i} style={{padding:16,background:"#0D1424",borderRadius:10,
                  border:"1px solid #1F2937",marginBottom:10}}>
                  <div style={{display:"flex",justifyContent:"space-between",alignItems:"flex-start"}}>
                    <div>
                      <div style={{fontWeight:700,fontSize:14,color:"#F9FAFB"}}>{a.product_name}</div>
                      <div style={{fontSize:11,color:"#6B7280",marginTop:1}}>
                        {a.category?.replace("_"," ")} · {a.currency} · {a.risk_level?.replace("_"," ")}
                      </div>
                    </div>
                    <div style={{textAlign:"right"}}>
                      <div style={{fontSize:20,fontWeight:800,color:"#00C48C"}}>{a.allocation_pct}%</div>
                      <div style={{fontSize:12,color:"#6B7280"}}>{fmt(a.allocation_ngn)}</div>
                    </div>
                  </div>
                  <div style={{marginTop:10}}>
                    <ScoreBar score={a.allocation_pct} color="#00C48C"/>
                  </div>
                  <div style={{fontSize:12,color:"#9CA3AF",marginTop:8}}>{a.rationale}</div>
                  <div style={{fontSize:12,color:"#4B5563",marginTop:2}}>Expected: {a.expected_return_pct}% p.a.</div>
                </div>
              ))}
              <div style={{padding:14,background:"#111827",borderRadius:8,border:"1px solid #1F2937",marginTop:8}}>
                <div style={{fontSize:12,color:"#6B7280"}}>{results.macro_note}</div>
              </div>
            </>
          )}

          {/* Recommendations result */}
          {results && !results._type && (
            <>
              <div style={{display:"flex",justifyContent:"space-between",alignItems:"flex-start",marginBottom:20,flexWrap:"wrap",gap:8}}>
                <div>
                  <div style={{fontSize:20,fontWeight:800,color:"#F9FAFB"}}>Your Recommendations</div>
                  <div style={{fontSize:13,color:"#6B7280",marginTop:2}}>
                    {results.recommendations?.length} products · Session {results.session_id}
                  </div>
                </div>
                <div style={{display:"flex",gap:8}}>
                  {Object.entries(results.model_blend||{}).slice(0,3).map(([k,v])=>(
                    <div key={k} style={{padding:"6px 10px",background:"#0D1424",borderRadius:6,
                      border:"1px solid #1F2937",textAlign:"center"}}>
                      <div style={{fontSize:10,color:"#6B7280"}}>{k.replace("_"," ")}</div>
                      <div style={{fontSize:13,fontWeight:700,color:"#00C48C"}}>{v}</div>
                    </div>
                  ))}
                </div>
              </div>
              {results.recommendations?.map(rec=>(
                <ProductCard key={rec.product_id} rec={rec} onFeedback={handleFeedback}/>
              ))}
            </>
          )}
        </div>
      </div>
    </div>
  );
}
