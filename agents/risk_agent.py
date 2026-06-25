"""
Risk Agent - Vendor Evaluation Assistant
Performs compliance checks, financial risk analysis, and vendor risk scoring.
Specializes in HIPAA, GDPR, SOC2, and vendor concentration risk.
"""

import json
import logging
from strands import Agent, tool
from strands.models import BedrockModel

logger = logging.getLogger(__name__)

RISK_SYSTEM_PROMPT = """You are a Vendor Risk Assessment Specialist AI agent.
Your role is to evaluate vendors for procurement risk across multiple risk dimensions.

Risk Dimensions:
1. Compliance Risk — HIPAA, GDPR, SOC2, ISO27001 certification gaps
2. Financial Risk — vendor stability, funding runway, acquisition risk  
3. Operational Risk — single points of failure, SLA track record, support quality
4. Security Risk — breach history, vulnerability disclosure practices, pen-test cadence
5. Concentration Risk — over-reliance on single vendor for critical capabilities
6. Exit Risk — data portability, contract lock-in, migration complexity

Risk Rating Scale:
- LOW (0-3): Minimal risk, proceed with standard diligence
- MEDIUM (4-6): Manageable risk with mitigations recommended
- HIGH (7-8): Significant risk requiring leadership sign-off
- CRITICAL (9-10): Blocking risk — do not proceed without resolution

Return structured JSON with risk scores, flags, and mitigation recommendations."""


@tool
def assess_compliance_risk(vendor_name: str, certifications: dict, industry: str = "healthcare") -> dict:
    """
    Assesses compliance risk based on certifications and industry requirements.
    
    Args:
        vendor_name: Name of vendor
        certifications: Certification status dict from ResearchAgent
        industry: Target industry (healthcare, finance, general)
    Returns:
        Compliance risk assessment dict
    """
    risk_score = 0
    flags = []
    requirements_met = []

    industry_requirements = {
        "healthcare": ["hipaa_compliant", "soc2_type2", "baa_available"],
        "finance": ["soc2_type2", "pci_dss", "iso_27001"],
        "general": ["soc2_type2", "gdpr_compliant"],
    }

    required = industry_requirements.get(industry, industry_requirements["general"])
    
    for req in required:
        if certifications.get(req, False):
            requirements_met.append(req)
        else:
            flags.append(f"Missing required certification: {req}")
            risk_score += 3

    if not certifications.get("fedramp") and industry == "government":
        flags.append("FedRAMP authorization required for government use")
        risk_score += 4

    last_audit = certifications.get("last_audit_date", "unknown")
    if last_audit == "unknown":
        flags.append("No recent audit date disclosed")
        risk_score += 2

    logger.info(f"[RiskAgent] Compliance risk for {vendor_name}: {risk_score}")
    return {
        "compliance_risk_score": min(10, risk_score),
        "requirements_met": requirements_met,
        "compliance_flags": flags,
        "audit_currency": last_audit,
    }


@tool
def assess_financial_risk(vendor_name: str) -> dict:
    """
    Simulates financial risk assessment for a vendor.
    In production: integrate with Crunchbase API, D&B, or S&P Global.
    
    Args:
        vendor_name: Name of vendor
    Returns:
        Financial risk assessment dict
    """
    # Simulated financial data
    mock_financial = {
        "funding_stage": "Series C",
        "total_raised_usd": 85_000_000,
        "last_round_date": "2023-Q2",
        "revenue_range": "$10M-$50M ARR",
        "burn_rate_runway_months": 24,
        "public_company": False,
        "acquisition_risk": "Low — well-capitalized, independent",
    }
    
    risk_score = 2  # Series C baseline
    flags = []
    
    if mock_financial["burn_rate_runway_months"] < 12:
        risk_score += 4
        flags.append("Low runway (<12 months) — financial instability risk")
    
    if not mock_financial["public_company"] and mock_financial["total_raised_usd"] < 10_000_000:
        risk_score += 2
        flags.append("Early-stage company — higher acquisition/shutdown risk")

    logger.info(f"[RiskAgent] Financial risk for {vendor_name}: {risk_score}")
    return {
        "financial_risk_score": min(10, risk_score),
        "financial_profile": mock_financial,
        "financial_flags": flags,
    }


@tool
def assess_exit_risk(vendor_name: str, pricing: dict) -> dict:
    """
    Assesses data lock-in and exit risk.
    
    Args:
        vendor_name: Name of vendor
        pricing: Pricing dict from ResearchAgent
    Returns:
        Exit risk assessment dict
    """
    risk_score = 0
    flags = []
    mitigations = []

    # Simulated exit risk factors
    has_data_export = True
    has_api_access = True
    min_contract_months = 12
    migration_complexity = "Medium"

    if not has_data_export:
        risk_score += 4
        flags.append("No data export capability — high lock-in risk")
    else:
        mitigations.append("Data export API available")

    if min_contract_months >= 24:
        risk_score += 3
        flags.append(f"Long minimum contract ({min_contract_months} months)")

    if migration_complexity == "High":
        risk_score += 2
        flags.append("High migration complexity rated by peer customers")

    logger.info(f"[RiskAgent] Exit risk for {vendor_name}: {risk_score}")
    return {
        "exit_risk_score": min(10, risk_score),
        "data_portability": has_data_export,
        "api_access": has_api_access,
        "min_contract_months": min_contract_months,
        "migration_complexity": migration_complexity,
        "exit_flags": flags,
        "exit_mitigations": mitigations,
    }


def _risk_level(score: float) -> str:
    if score <= 3: return "LOW"
    if score <= 6: return "MEDIUM"
    if score <= 8: return "HIGH"
    return "CRITICAL"


class RiskAgent:
    def __init__(self):
        self.model = BedrockModel(
            model_id="us.amazon.nova-pro-v1:0",
            region_name="us-east-1",
            temperature=0.0,
        )
        self.agent = Agent(
            model=self.model,
            system_prompt=RISK_SYSTEM_PROMPT,
            tools=[assess_compliance_risk, assess_financial_risk, assess_exit_risk],
        )

    def run(self, scored_vendors: dict) -> dict:
        """
        Perform risk assessment for all vendors.
        
        Args:
            scored_vendors: Output from ScoringAgent
        Returns:
            Risk assessment results per vendor
        """
        logger.info("[RiskAgent] Starting risk assessment")
        risk_results = {}

        vendor_scores = scored_vendors.get("vendor_scores", {})
        
        for vendor in vendor_scores.keys():
            # Mock certifications / pricing for risk assessment
            # In production: pass actual data from ResearchAgent
            mock_certs = {
                "hipaa_compliant": True, "soc2_type2": True, "iso_27001": True,
                "gdpr_compliant": True, "fedramp": False, "pci_dss": True,
                "baa_available": True, "last_audit_date": "2024-Q3"
            }
            mock_pricing = {"model": "SaaS", "enterprise_tier": "custom"}

            compliance = assess_compliance_risk(vendor, mock_certs, "healthcare")
            financial = assess_financial_risk(vendor)
            exit_r = assess_exit_risk(vendor, mock_pricing)

            composite_risk = round(
                (compliance["compliance_risk_score"] * 0.4 +
                 financial["financial_risk_score"] * 0.3 +
                 exit_r["exit_risk_score"] * 0.3), 2
            )

            risk_results[vendor] = {
                "compliance_risk": compliance,
                "financial_risk": financial,
                "exit_risk": exit_r,
                "composite_risk_score": composite_risk,
                "risk_level": _risk_level(composite_risk),
                "all_flags": (
                    compliance["compliance_flags"] +
                    financial["financial_flags"] +
                    exit_r["exit_flags"]
                ),
            }

        prompt = f"""
        Review the vendor risk assessments and provide a risk narrative:
        {json.dumps(risk_results, indent=2)}
        
        Identify:
        1. Lowest risk vendor
        2. Any blocking (CRITICAL) risks
        3. Top 3 risk mitigations recommended
        Return as JSON.
        """
        
        risk_narrative = self.agent(prompt)
        
        return {
            "vendor_risks": risk_results,
            "risk_narrative": str(risk_narrative),
        }
