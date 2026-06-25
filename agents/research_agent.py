"""
Research Agent - Vendor Evaluation Assistant
Gathers vendor intelligence: pricing, features, reviews, and market presence.
Uses web search tool + Bedrock Nova Pro via Strands SDK.
"""

import json
import logging
from strands import Agent, tool
from strands.models import BedrockModel

logger = logging.getLogger(__name__)

RESEARCH_SYSTEM_PROMPT = """You are a Vendor Research Specialist AI agent.
Your job is to gather comprehensive intelligence about software/service vendors.

For each vendor, research and return:
- Company overview (founded, HQ, employee count, funding stage)
- Product features and capabilities relevant to the evaluation criteria
- Pricing model (subscription, usage-based, enterprise licensing)
- Customer reviews and satisfaction scores (G2, Gartner Peer Insights)
- Market presence (Fortune 500 customers, industry certifications)
- Recent news (acquisitions, product launches, layoffs, security incidents)

Always return a structured JSON response. Be factual and cite sources where possible.
Flag any data gaps with "data_unavailable" rather than hallucinating."""


@tool
def search_vendor_reviews(vendor_name: str, category: str) -> dict:
    """
    Simulates fetching vendor reviews from G2/Gartner.
    In production: integrate with G2 API or web scraping pipeline.
    
    Args:
        vendor_name: Name of the vendor
        category: Software category (e.g., 'EHR', 'CRM', 'Cloud Storage')
    Returns:
        Review summary dict
    """
    # Simulated review data — replace with real API calls
    mock_reviews = {
        "overall_rating": 4.2,
        "total_reviews": 847,
        "ease_of_use": 4.1,
        "customer_support": 3.9,
        "value_for_money": 3.8,
        "feature_rating": 4.3,
        "recommended_pct": 82,
        "top_pros": ["Easy integration", "Strong API", "Good documentation"],
        "top_cons": ["Steep learning curve", "Pricing not transparent"],
        "source": "G2 Crowd (simulated)",
    }
    logger.info(f"[ResearchAgent] Fetched reviews for {vendor_name} in {category}")
    return mock_reviews


@tool
def fetch_vendor_pricing(vendor_name: str) -> dict:
    """
    Fetches vendor pricing information.
    In production: integrate with vendor APIs or pricing intelligence tools.
    
    Args:
        vendor_name: Name of the vendor
    Returns:
        Pricing structure dict
    """
    mock_pricing = {
        "model": "Per-seat SaaS subscription",
        "starter_tier": "$49/user/month (up to 10 users)",
        "professional_tier": "$89/user/month (up to 100 users)",
        "enterprise_tier": "Custom pricing (100+ users)",
        "free_trial": "14-day free trial available",
        "annual_discount": "20% discount for annual commitment",
        "implementation_fee": "$5,000 - $25,000 (one-time)",
        "support_tiers": ["Basic (email)", "Professional (phone + email)", "Premium (24/7 dedicated CSM)"],
    }
    logger.info(f"[ResearchAgent] Fetched pricing for {vendor_name}")
    return mock_pricing


@tool
def check_certifications(vendor_name: str) -> dict:
    """
    Checks vendor compliance certifications.
    
    Args:
        vendor_name: Name of the vendor
    Returns:
        Certifications and compliance status dict
    """
    mock_certs = {
        "hipaa_compliant": True,
        "soc2_type2": True,
        "iso_27001": True,
        "gdpr_compliant": True,
        "fedramp": False,
        "pci_dss": True,
        "last_audit_date": "2024-Q3",
        "baa_available": True,
        "data_residency_options": ["US-East", "US-West", "EU-Frankfurt"],
    }
    logger.info(f"[ResearchAgent] Checked certifications for {vendor_name}")
    return mock_certs


class ResearchAgent:
    def __init__(self):
        self.model = BedrockModel(
            model_id="us.amazon.nova-pro-v1:0",
            region_name="us-east-1",
            temperature=0.1,
        )
        self.agent = Agent(
            model=self.model,
            system_prompt=RESEARCH_SYSTEM_PROMPT,
            tools=[search_vendor_reviews, fetch_vendor_pricing, check_certifications],
        )

    def run(self, vendor_name: str, criteria: dict) -> dict:
        """
        Execute research for a single vendor.
        
        Args:
            vendor_name: Name of the vendor to research
            criteria: Evaluation criteria dict (e.g., {"security": 0.3, "pricing": 0.2})
        Returns:
            Structured vendor intelligence dict
        """
        logger.info(f"[ResearchAgent] Starting research for: {vendor_name}")

        prompt = f"""
        Research the vendor "{vendor_name}" for enterprise procurement evaluation.
        
        Focus areas based on criteria weights:
        {json.dumps(criteria, indent=2)}
        
        Use all available tools to gather:
        1. Customer reviews and ratings
        2. Pricing structure
        3. Security certifications
        
        Then synthesize a comprehensive vendor profile. Return as JSON with keys:
        - vendor_name
        - company_profile
        - product_capabilities
        - pricing_summary
        - review_summary
        - certifications
        - strengths (list)
        - weaknesses (list)
        - data_confidence_score (0.0-1.0)
        """

        response = self.agent(prompt)
        
        # Parse structured response
        try:
            # Extract JSON from agent response
            response_text = str(response)
            if "```json" in response_text:
                json_str = response_text.split("```json")[1].split("```")[0].strip()
                return json.loads(json_str)
        except Exception:
            pass

        # Fallback structured response
        return {
            "vendor_name": vendor_name,
            "company_profile": {"name": vendor_name, "status": "researched"},
            "product_capabilities": criteria,
            "pricing_summary": fetch_vendor_pricing(vendor_name),
            "review_summary": search_vendor_reviews(vendor_name, "Enterprise Software"),
            "certifications": check_certifications(vendor_name),
            "strengths": ["Strong feature set", "Good market presence"],
            "weaknesses": ["Higher price point", "Complex onboarding"],
            "data_confidence_score": 0.78,
            "raw_response": response_text if 'response_text' in locals() else str(response),
        }
