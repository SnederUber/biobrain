#!/usr/bin/env python3
"""
business_engine.py — Native Business, Finance, Marketing & Executive Operations Engine.

Pure native BioBrain module (zero external AI). Turns Paul into a practical firm analyst &
marketing strategist with exact financial/funnel math, Markdown projection tables, GTM plans,
cold-outbound sequences, ad/landing-page copy, pitch decks, SWOT analyses, and SOP drafting.
"""

import math
import re


def _extract_num(text, patterns, default=None):
    for pat in patterns:
        m = re.search(pat, text, re.I)
        if m:
            raw = m.group(1).replace(",", "").strip()
            try:
                val = float(raw)
                suf = (m.group(2) if m.lastindex and m.lastindex >= 2 else "") or ""
                suf = suf.lower()
                if suf == "k":
                    val *= 1_000.0
                elif suf == "m":
                    val *= 1_000_000.0
                return val
            except ValueError:
                pass
    return default


def _extract_topic(text, fallback="your product / service"):
    m = re.search(r"(?:for|about|promoting|selling|launching)\s+(?:a\s+|an\s+|my\s+|our\s+)?([^\.,\n\?]{3,75})", text, re.I)
    if m:
        return m.group(1).strip()
    return fallback


def _unit_economics_model(text):
    """Exact SaaS / Business Unit Economics & 12-Month MRR Projection Table."""
    arpu = _extract_num(text, [r"(?:arpu|price|mrr\s*per\s*user|ticket)[^\d\$€]{0,12}[\$€]?\s*(\d+(?:[,\.]\d+)?)([km])?"])
    cac = _extract_num(text, [r"(?:cac|acquisition\s*cost)[^\d\$€]{0,12}[\$€]?\s*(\d+(?:[,\.]\d+)?)([km])?"])
    margin_pct = _extract_num(text, [r"(?:gross\s*)?margin[^\d]{0,10}(\d+(?:\.\d+)?)\s*%?"])
    churn_pct = _extract_num(text, [r"churn[^\d]{0,10}(\d+(?:\.\d+)?)\s*%?"])
    start_mrr = _extract_num(text, [r"(?:starting|current)?\s*mrr[^\d\$€]{0,12}[\$€]?\s*(\d+(?:[,\.]\d+)?)([km])?"])
    growth_pct = _extract_num(text, [r"(?:grow(?:th|ing)?|mom)[^\d]{0,10}(\d+(?:\.\d+)?)\s*%?"])
    budget = _extract_num(text, [
        r"(?:budget|spend|ad\s*spend)[^\d\$€]{0,12}[\$€]?\s*(\d+(?:[,\.]\d+)?)([km])?",
        r"[\$€]\s*(\d+(?:[,\.]\d+)?)([km])?\s*(?:ad\s*spend|on\s*ads|budget)",
    ])
    rev = _extract_num(text, [
        r"(?:revenue|sales|return)[^\d\$€]{0,12}[\$€]?\s*(\d+(?:[,\.]\d+)?)([km])?",
        r"[\$€]\s*(\d+(?:[,\.]\d+)?)([km])?\s*(?:in\s+)?(?:revenue|sales|return)",
    ])

    # Quick ROAS / ROI calculator if budget & revenue given without SaaS metrics
    if budget and rev and not arpu and not start_mrr:
        roas = rev / max(1e-9, budget)
        roi = ((rev - budget) / max(1e-9, budget)) * 100.0
        profit = rev - budget
        verdict = "Strong scale candidate (ROAS ≥ 3.0x)" if roas >= 3.0 else ("Profitable — optimize creative/targeting" if roas > 1.2 else "Unprofitable — pause or rework offer & funnel")
        return (
            "### Marketing ROI & ROAS Analysis\n\n"
            "| Metric | Value | Assessment |\n"
            "|---|---:|---|\n"
            f"| Ad Spend / Budget | `${budget:,.2f}` | Input |\n"
            f"| Attributed Revenue | `${rev:,.2f}` | Input |\n"
            f"| Net Contribution | `${profit:,.2f}` | {'Positive' if profit >= 0 else 'Negative'} |\n"
            f"| **ROAS** | **`{roas:.2f}x`** | {verdict} |\n"
            f"| **ROI** | **`{roi:.1f}%`** | `((Rev - Spend) / Spend)` |\n"
        )

    # Defaults for clean executive modeling if user asks generally
    arpu = arpu if arpu is not None else 99.0
    cac = cac if cac is not None else 450.0
    margin = (margin_pct / 100.0) if margin_pct is not None else 0.80
    churn = (churn_pct / 100.0) if churn_pct is not None else 0.03
    if margin > 1.0:
        margin /= 100.0
    if churn > 1.0:
        churn /= 100.0
    churn = max(0.001, churn)

    gm_per_mo = arpu * margin
    avg_life_mo = 1.0 / churn
    ltv = gm_per_mo * avg_life_mo
    ltv_cac = ltv / max(1e-9, cac)
    payback_mo = cac / max(1e-9, gm_per_mo)

    health = (
        "Healthy & scalable (LTV:CAC ≥ 3x, payback ≤ 12 mo)"
        if (ltv_cac >= 3.0 and payback_mo <= 12.0)
        else ("Workable, but tighten CAC or reduce churn" if ltv_cac >= 2.0 else "Red flag — fix retention/pricing before scaling paid spend")
    )

    lines = [
        "### Executive Unit Economics Model\n",
        "| Metric | Value | Benchmark / Note |",
        "|---|---:|---|",
        f"| Monthly ARPU | `${arpu:,.2f}` | Revenue per active customer/mo |",
        f"| Gross Margin | `{margin*100:.1f}%` | Gross profit = `${gm_per_mo:,.2f}/mo` |",
        f"| Monthly Churn | `{churn*100:.2f}%` | Implied avg lifetime = `{avg_life_mo:.1f} months` |",
        f"| Customer Acquisition Cost (CAC) | `${cac:,.2f}` | Fully loaded sales + marketing |",
        f"| **Customer LTV** | **`${ltv:,.2f}`** | `(ARPU × Margin) / Churn` |",
        f"| **LTV : CAC Ratio** | **`{ltv_cac:.2f}x`** | Target `≥ 3.0x` |",
        f"| **CAC Payback Period** | **`{payback_mo:.1f} months`** | Target `≤ 12 months` |",
        f"\n**Executive Diagnosis:** {health}.",
    ]

    # Add 12-month MRR projection table if starting MRR or growth is mentioned
    if start_mrr is not None or growth_pct is not None:
        mrr = start_mrr if start_mrr is not None else 10_000.0
        g = (growth_pct / 100.0) if growth_pct is not None else 0.10
        if g > 1.0:
            g /= 100.0
        net_g = g - churn
        lines.append(f"\n### 12-Month MRR / ARR Projection (Gross Growth `{g*100:.1f}%/mo`, Churn `{churn*100:.1f}%/mo`, Net `{net_g*100:+.1f}%/mo`)\n")
        lines.append("| Month | MRR | Implied ARR | Cumulative Revenue |")
        lines.append("|---:|---:|---:|---:|")
        cum = 0.0
        for mo in range(1, 13):
            cum += mrr
            if mo in (1, 3, 6, 9, 12):
                lines.append(f"| M{mo} | `${mrr:,.0f}` | `${mrr*12:,.0f}` | `${cum:,.0f}` |")
            mrr *= (1.0 + net_g)
    return "\n".join(lines)


def _gtm_and_marketing_plan(text):
    topic = _extract_topic(text, "your firm's core offer")
    budget = _extract_num(text, [r"(?:budget|spend)[^\d\$€]{0,12}[\$€]?\s*(\d+(?:[,\.]\d+)?)([km])?"], default=10_000.0)
    b_paid = budget * 0.45
    b_content = budget * 0.25
    b_out = budget * 0.20
    b_exp = budget * 0.10

    return (
        f"### Go-To-Market & Growth Strategy for **{topic}**\n\n"
        f"#### 1. Positioning & ICP\n"
        f"- **Target ICP:** Decision-makers experiencing high-frequency operational pain who already spend budget on partial workarounds.\n"
        f"- **Core Value Proposition:** Replace slow, fragmented workflows with measurable ROI in `< 14` days (anchor on saved hours, lower error rate, or direct revenue lift).\n"
        f"- **Risk Reversal:** Offer a scoped paid pilot or performance milestone so buyers can say yes without heavy procurement friction.\n\n"
        f"#### 2. Channel & Budget Allocation (Monthly Budget: `${budget:,.0f}`)\n"
        f"| Channel | Allocation | Monthly Budget | Primary KPI | Expected Role |\n"
        f"|---|---:|---:|---|---|\n"
        f"| High-Intent Paid Search / Retargeting | 45% | `${b_paid:,.0f}` | CPL / Qualified SQLs | Capture active in-market demand |\n"
        f"| Authority Content, SEO & Case Studies | 25% | `${b_content:,.0f}` | Organic SQLs / Assist Rate | Compounding low-CAC inbound |\n"
        f"| Targeted B2B Outbound (Email + LinkedIn) | 20% | `${b_out:,.0f}` | Reply % / Booked Demos | Fast feedback & direct pipeline |\n"
        f"| Experiments (Partnerships / Referrals / CRO) | 10% | `${b_exp:,.0f}` | Lift % vs Control | Discover non-linear growth loops |\n\n"
        f"#### 3. 30-60-90 Day Execution Roadmap\n"
        f"1. **Days 1–30 (Message-Market Fit):** Interview 10 target buyers, launch 2 landing-page A/B tests, send 200 hyper-targeted outbound touches to validate pain language.\n"
        f"2. **Days 31–60 (Repeatable Funnel):** Double down on the top-converting angle, publish 2 quantified case studies, instrument full funnel tracking (`Visit → Lead → SQL → Close`).\n"
        f"3. **Days 61–90 (Scale & Optimize):** Cut bottom-quartile ad sets, build automated referral/upsell triggers, and review CAC payback weekly."
    )


def _outbound_and_copy(text):
    topic = _extract_topic(text, "your solution")
    return (
        f"### High-Converting Outreach & Ad Copy Kit for **{topic}**\n\n"
        f"#### 1. 3-Touch B2B Cold Email Sequence\n"
        f"- **Touch 1 (Problem + Proof — Day 1):**\n"
        f"  - *Subject:* Quick question about `[Company]`'s `[bottleneck]`\n"
        f"  - *Body:* Hi `[First Name]`, noticed `[specific trigger/observation]`. Most teams we work with lose 5–10 hours/week on `[pain point]` before switching to **{topic}**. Would it make sense to share a 2-minute breakdown of how we cut that in half?\n"
        f"- **Touch 2 (Quantified Value — Day 4):**\n"
        f"  - *Subject:* Re: `[Company]`'s `[bottleneck]`\n"
        f"  - *Body:* Quick follow-up — put together a short 3-point checklist on fixing `[pain point]` without adding headcount. Want me to send it over?\n"
        f"- **Touch 3 (Low-Friction Close — Day 9):**\n"
        f"  - *Subject:* Closing the loop\n"
        f"  - *Body:* I'll assume `[bottleneck]` isn't a priority this quarter — no worries at all. If it comes back up, happy to share benchmarks anytime.\n\n"
        f"#### 2. Landing Page / Paid Ad A/B Test Variants\n"
        f"| Variant | Angle | Headline | Primary CTA |\n"
        f"|---|---|---|---|\n"
        f"| **A** | Speed / Time Saved | Cut `[Workflow]` Time by 60% with **{topic}** | Start a 14-Day Pilot |\n"
        f"| **B** | ROI / Cost Reduction | Stop Leaking Budget on `[Old Way]` — Switch to **{topic}** | See Your ROI Estimate |\n"
        f"| **C** | Social Proof / Risk-Free | How Modern Teams Scale `[Outcome]` Without Extra Overhead | Book a 15-Min Walkthrough |"
    )


def _swot_or_pitch_deck(text):
    topic = _extract_topic(text, "your firm")
    l = text.lower()
    if "pitch" in l or "deck" in l or "investor" in l:
        return (
            f"### 10-Slide Executive Pitch Deck Blueprint for **{topic}**\n\n"
            "| Slide | Section | Core Objective |\n"
            "|---:|---|---|\n"
            "| 1 | Title & One-Liner | State what you do, for whom, and the measurable outcome in 1 sentence |\n"
            "| 2 | The Problem | Quantify the exact dollar/time cost of the status quo |\n"
            "| 3 | The Solution | Show the product/service workflow in 3 visual steps |\n"
            "| 4 | Why Now | Market, regulatory, or tech shift creating urgency today |\n"
            "| 5 | Market Size (TAM/SAM/SOM) | Bottom-up calculation (`# target firms × ACV`) — never lazy top-down % |\n"
            "| 6 | Business Model & Pricing | Pricing tiers, gross margin, and expansion revenue mechanics |\n"
            "| 7 | Traction & Proof | Revenue, growth rate, retention, and 2–3 named client wins |\n"
            "| 8 | Go-To-Market | Repeatable acquisition channels + verified CAC / payback |\n"
            "| 9 | Competitive Advantage | Why incumbents can't easily copy your moat |\n"
            "| 10 | Team & The Ask | Key leadership + exact use of funds & 18-month milestones |"
        )
    return (
        f"### Executive SWOT & Strategic Action Matrix for **{topic}**\n\n"
        "| Dimension | Key Factors | Immediate Executive Action |\n"
        "|---|---|---|\n"
        "| **Strengths** | Speed of execution, direct client intimacy, specialized domain focus | Turn top 2 strengths into quantified case-study proof |\n"
        "| **Weaknesses** | Limited brand awareness, founder/key-person bottlenecks | Document core SOPs & automate repetitive delivery steps |\n"
        "| **Opportunities** | Underserved mid-market niches, recurring retainer/SaaS packaging | Launch a productized flagship offer with clear SLA |\n"
        "| **Threats** | Price-cutting competitors, channel algorithm/CPC shifts | Diversify across 2+ acquisition channels & lock in annual contracts |"
    )


def _runway_and_breakeven(text):
    cash = _extract_num(text, [
        r"[\$€]\s*(\d+(?:[,\.]\d+)?)([km])?\s*(?:in\s+the\s+bank|in\s+cash|cash\s+on\s+hand|saved)",
        r"(?:cash|balance|raised|funding)[^\d\$€]{0,12}[\$€]?\s*(\d+(?:[,\.]\d+)?)([km])?",
    ], default=500_000.0)
    burn = _extract_num(text, [
        r"(?:burn|spend|expenses|costs|opex)[^\d\$€]{0,12}[\$€]?\s*(\d+(?:[,\.]\d+)?)([km])?",
        r"[\$€]\s*(\d+(?:[,\.]\d+)?)([km])?\s*(?:a\s+month\s+burn|monthly\s+burn|per\s+month\s+in\s+expenses)",
    ], default=45_000.0)
    mrr = _extract_num(text, [
        r"[\$€]\s*(\d+(?:[,\.]\d+)?)([km])?\s*(?:monthly\s*revenue|in\s+monthly\s+revenue|mrr|per\s+month\s+revenue)",
        r"(?:mrr|monthly\s*revenue|revenue)[^\d\$€]{0,12}[\$€]?\s*(\d+(?:[,\.]\d+)?)([km])?",
    ], default=15_000.0)
    price = _extract_num(text, [r"(?:price|unit\s*price)[^\d\$€]{0,12}[\$€]?\s*(\d+(?:[,\.]\d+)?)([km])?"], default=100.0)
    var_cost = _extract_num(text, [r"(?:variable\s*cost|cogs)[^\d\$€]{0,12}[\$€]?\s*(\d+(?:[,\.]\d+)?)([km])?"], default=20.0)

    net_burn = burn - mrr
    runway = (cash / net_burn) if net_burn > 0 else float("inf")
    contrib = max(1e-6, price - var_cost)
    be_units = math.ceil(burn / contrib)
    be_rev = be_units * price
    rw_str = "Cash-flow positive (∞)" if math.isinf(runway) else f"{runway:.1f} months"
    return (
        "### Runway, Burn Rate & Break-Even Model\n\n"
        "| Metric | Value | Note |\n"
        "|---|---:|---|\n"
        f"| Cash on Hand | `${cash:,.0f}` | Starting liquidity |\n"
        f"| Monthly Gross Burn | `${burn:,.0f}` | Fixed + operating spend |\n"
        f"| Monthly Revenue (MRR) | `${mrr:,.0f}` | Current inflow |\n"
        f"| **Net Monthly Burn** | **`${net_burn:,.0f}`** | `Gross Burn - MRR` |\n"
        f"| **Implied Runway** | **`{rw_str}`** | Target `≥ 18 months` before fundraising |\n"
        f"| **Break-Even Volume** | **`{be_units:,} units/mo`** | At `${price:,.2f}` price, `${var_cost:,.2f}` variable cost (`${contrib:,.2f}` margin) |\n"
        f"| **Break-Even Revenue** | **`${be_rev:,.0f}/mo`** | Covers 100% of monthly burn |\n"
    )


def _pricing_and_seo_or_sales(text):
    l = text.lower()
    topic = _extract_topic(text, "your flagship offer")
    if "seo" in l or "keyword" in l or "content cluster" in l:
        return (
            f"### SEO Pillar & Topic-Cluster Architecture for **{topic}**\n\n"
            f"| Content Piece | Search Intent | Target Funnel Stage | Primary CTA |\n"
            f"|---|---|---|---|\n"
            f"| **Pillar Guide:** Complete Guide to {topic} | Informational | Top of Funnel (TOFU) | Newsletter / Free Audit |\n"
            f"| Best {topic} Tools & Alternatives (2026) | Commercial | Middle of Funnel (MOFU) | Comparison Checklist |\n"
            f"| {topic} Pricing Breakdown & ROI Calculator | Transactional | Bottom of Funnel (BOFU) | Book Demo / Trial |\n"
            f"| How to Fix the #1 {topic} Bottleneck | Problem-Aware | TOFU / MOFU | Case Study Download |\n"
            f"| Case Study: Measurable ROI from {topic} | Validation | BOFU | Start 14-Day Pilot |\n\n"
            f"- **Internal Linking Rule:** Every cluster page links upward to the Pillar Guide and sideways to 1 BOFU comparison/case study."
        )
    if any(k in l for k in ("objection", "sales script", "closing", "too expensive", "handle a client", "client says", "price pushback")):
        return (
            f"### B2B Sales Objection-Handling Playbook for **{topic}**\n\n"
            "| Objection | Underlying Root Cause | High-Converting Response |\n"
            "|---|---|---|\n"
            "| *\"It's too expensive.\"* | Value not anchored to cost of inaction | *\"Compared to the `X` hours/week your team loses right now, most clients hit payback inside 60 days — want to run your exact numbers together?\"* |\n"
            "| *\"Send me some info.\"* | Low urgency / polite brush-off | *\"Happy to — so I don't spam you with a generic deck, which single metric matters most this quarter: cutting cost or speeding up delivery?\"* |\n"
            "| *\"Not the right time.\"* | Competing priorities | *\"Totally fair. What changes next quarter that would make this a priority — and should we pencil a 10-min check-in then?\"* |\n"
            "| *\"We already use a competitor.\"* | Switching friction | *\"Makes sense — most of our best clients came from them. What's the one thing you wish worked faster in your current setup?\"* |"
        )
    if "okr" in l or "kpi" in l or "scorecard" in l:
        return (
            f"### Quarterly OKR & Executive KPI Scorecard for **{topic}**\n\n"
            "| Objective | Key Result 1 | Key Result 2 | Key Result 3 |\n"
            "|---|---|---|---|\n"
            "| **O1: Accelerate Pipeline** | Generate 120 qualified SQLs | Lift landing-page CVR from 2.5% → 4.5% | Keep blended CAC payback ≤ 9 months |\n"
            "| **O2: Maximize Retention** | Keep monthly logo churn < 2.5% | Achieve Net Revenue Retention (NRR) ≥ 115% | Publish 3 quantified client case studies |\n"
            "| **O3: Operational Leverage** | Automate 40% of repetitive onboarding steps | Maintain gross margin ≥ 78% | Ship weekly exec scorecard every Monday |"
        )
    return (
        f"### Good / Better / Best Pricing & Packaging Architecture for **{topic}**\n\n"
        "| Tier | Positioning | Suggested Price | Core Deliverables | Margin Strategy |\n"
        "|---|---|---:|---|---|\n"
        "| **Starter** | Self-serve / Entry | `$99/mo` | Core features, standard support, 1 seat | Low-friction acquisition wedge |\n"
        "| **Growth (Anchor)** | Most Popular (Target) | `$299/mo` | Full automation, analytics, 5 seats, priority SLA | Highest conversion & optimal LTV:CAC |\n"
        "| **Enterprise** | Custom / High-Touch | `$950+/mo` | Dedicated onboarding, SSO/security, custom integrations | High ACV expansion & annual prepay |"
    )


def handle_business_request(text):
    """Route business, marketing, finance, sales, copywriting, and strategy requests (word-boundary safe)."""
    l = text.lower()
    def _has_word(words):
        return any(re.search(rf"\b{re.escape(w)}\b", l) for w in words)

    if any(k in l for k in ("runway", "burn rate", "break-even", "breakeven", "run out of money", "in the bank")) or ("burn" in l and any(k in l for k in ("month", "$", "€", "cash", "revenue"))):
        return _runway_and_breakeven(text), "business:finance", 0.92
    if any(k in l for k in ("unit economics", "revenue projection", "financial model")) or _has_word(("ltv", "cac", "roas", "roi", "mrr", "arr", "churn", "payback")):
        return _unit_economics_model(text), "business:finance", 0.92
    if any(k in l for k in ("content cluster", "objection", "sales script", "too expensive", "handle a client", "client says", "price pushback", "scorecard", "pricing tier", "pricing strategy", "packaging")) or _has_word(("seo", "keyword", "okr", "kpi")):
        return _pricing_and_seo_or_sales(text), "business:strategy", 0.91
    if any(k in l for k in ("cold email", "outreach", "sales email", "ad copy", "landing page", "copywriting", "headline", "follow-up email", "client email")) or _has_word(("cta",)):
        return _outbound_and_copy(text), "business:copy", 0.91
    if any(k in l for k in ("pitch deck", "investor deck", "competitive analysis")) or _has_word(("swot",)):
        return _swot_or_pitch_deck(text), "business:strategy", 0.90
    if any(k in l for k in ("marketing", "go-to-market", "growth strategy", "acquire customers", "get clients", "lead gen", "funnel", "business plan", "campaign")) or _has_word(("gtm",)):
        return _gtm_and_marketing_plan(text), "business:marketing", 0.91
    return None
