"""
Scoring Agent - Vendor Evaluation Assistant
Performs quantitative multi-criteria scoring using weighted decision matrix.
Uses Amazon Bedrock Nova Pro via Strands SDK.
"""

import json
import logging
from strands import Agent, tool
from strands.models import BedrockModel

logger = logging.getLogger(__name__)

SCORING_SYSTEM_PROMPT = """You are a Vendor Scoring Specialist AI agent.
Your role is to apply a rigorous quantitative scoring framework to vendor research data.

Scoring Framework:
- Apply weighted multi-criteria decision analysis (MCDA)
- Normalize all scores to a 0-10 scale per criterion
- Apply weight multipliers to compute weighted scores
- Calculate composite scores and generate vendor rankings
- Identify score differentiators between vendors

Always return structured JSON with detailed score breakdowns.
Be objective and consistent — same criteria must be evaluated with same rubric across all vendors."""


@tool
def compute_weighted_score(vendor_scores: dict, weights: dict) -> dict:
    """
    Computes weighted composite score for a vendor.
    
    Args:
        vendor_scores: Raw scores per criterion {criterion: score_0_to_10}
        weights: Weight per criterion {criterion: weight_0_to_1}
    Returns:
        Weighted score breakdown dict
    """
    total_weight = sum(weights.values())
    normalized_weights = {k: v / total_weight for k, v in weights.items()}
    
    weighted_scores = {}
    composite = 0.0
    
    for criterion, raw_score in vendor_scores.items():
        weight = normalized_weights.get(criterion, 0)
        weighted = raw_score * weight
        weighted_scores[criterion] = {
            "raw_score": raw_score,
            "weight": weight,
            "weighted_score": round(weighted, 3),
        }
        composite += weighted
    
    logger.info(f"[ScoringAgent] Computed composite score: {composite:.2f}")
    return {
        "weighted_scores": weighted_scores,
        "composite_score": round(composite, 3),
        "grade": _score_to_grade(composite),
    }


def _score_to_grade(score: float) -> str:
    if score >= 8.5: return "A+"
    if score >= 8.0: return "A"
    if score >= 7.5: return "A-"
    if score >= 7.0: return "B+"
    if score >= 6.5: return "B"
    if score >= 6.0: return "B-"
    if score >= 5.5: return "C+"
    return "C"


@tool
def rank_vendors(vendor_composites: dict) -> list:
    """
    Ranks vendors by composite score.
    
    Args:
        vendor_composites: {vendor_name: composite_score}
    Returns:
        Sorted list of (vendor, score, rank)
    """
    ranked = sorted(vendor_composites.items(), key=lambda x: x[1], reverse=True)
    return [{"rank": i+1, "vendor": v, "score": s} for i, (v, s) in enumerate(ranked)]


@tool
def identify_score_gaps(vendor_scores_matrix: dict) -> dict:
    """
    Identifies largest score gaps between vendors per criterion.
    
    Args:
        vendor_scores_matrix: {vendor: {criterion: score}}
    Returns:
        Gap analysis per criterion
    """
    criteria = set()
    for scores in vendor_scores_matrix.values():
        criteria.update(scores.keys())
    
    gaps = {}
    for criterion in criteria:
        scores_for_criterion = {
            v: s.get(criterion, 0) 
            for v, s in vendor_scores_matrix.items()
        }
        max_vendor = max(scores_for_criterion, key=scores_for_criterion.get)
        min_vendor = min(scores_for_criterion, key=scores_for_criterion.get)
        gaps[criterion] = {
            "best_vendor": max_vendor,
            "best_score": scores_for_criterion[max_vendor],
            "worst_vendor": min_vendor,
            "worst_score": scores_for_criterion[min_vendor],
            "gap": round(scores_for_criterion[max_vendor] - scores_for_criterion[min_vendor], 2),
        }
    
    return gaps


class ScoringAgent:
    def __init__(self):
        self.model = BedrockModel(
            model_id="us.amazon.nova-pro-v1:0",
            region_name="us-east-1",
            temperature=0.0,  # Deterministic scoring
        )
        self.agent = Agent(
            model=self.model,
            system_prompt=SCORING_SYSTEM_PROMPT,
            tools=[compute_weighted_score, rank_vendors, identify_score_gaps],
        )

    def _extract_raw_scores(self, vendor_name: str, research: dict) -> dict:
        """Extract raw 0-10 scores from research data."""
        reviews = research.get("review_summary", {})
        certs = research.get("certifications", {})
        pricing = research.get("pricing_summary", {})
        
        # Derive scores from research intelligence
        feature_score = reviews.get("feature_rating", 7.0)
        support_score = reviews.get("customer_support", 7.0)
        
        cert_count = sum([
            certs.get("hipaa_compliant", False),
            certs.get("soc2_type2", False),
            certs.get("iso_27001", False),
            certs.get("gdpr_compliant", False),
        ])
        security_score = min(10, cert_count * 2.5)
        
        # Pricing value: inverse of tier cost estimation
        value_score = reviews.get("value_for_money", 6.5)
        ease_score = reviews.get("ease_of_use", 7.0)
        
        return {
            "features": round(feature_score, 1),
            "security": round(security_score, 1),
            "support": round(support_score, 1),
            "value": round(value_score, 1),
            "ease_of_use": round(ease_score, 1),
            "integration": round((feature_score + ease_score) / 2, 1),
        }

    def run(self, research_data: dict, weights: dict) -> dict:
        """
        Score all vendors from research data.
        
        Args:
            research_data: {vendor_name: research_dict} from ResearchAgent
            weights: Criterion weights for scoring
        Returns:
            Full scoring results with rankings
        """
        logger.info(f"[ScoringAgent] Scoring {len(research_data)} vendors")
        
        vendor_raw_scores = {}
        vendor_composites = {}
        detailed_scores = {}

        for vendor, research in research_data.items():
            raw_scores = self._extract_raw_scores(vendor, research)
            vendor_raw_scores[vendor] = raw_scores
            
            scored = compute_weighted_score(raw_scores, weights)
            detailed_scores[vendor] = scored
            vendor_composites[vendor] = scored["composite_score"]

        ranking = rank_vendors(vendor_composites)
        gaps = identify_score_gaps(vendor_raw_scores)
        top_vendor = ranking[0]["vendor"] if ranking else None

        prompt = f"""
        Review this vendor scoring analysis and provide insights:
        
        Detailed Scores: {json.dumps(detailed_scores, indent=2)}
        Rankings: {json.dumps(ranking, indent=2)}
        Score Gaps: {json.dumps(gaps, indent=2)}
        
        Provide:
        1. Scoring narrative (2-3 sentences)
        2. Key differentiators between top 2 vendors
        3. Any scoring concerns or caveats
        Return as JSON.
        """
        
        narrative = self.agent(prompt)
        
        return {
            "vendor_scores": detailed_scores,
            "rankings": ranking,
            "score_gaps": gaps,
            "top_vendor": top_vendor,
            "scoring_narrative": str(narrative),
        }
