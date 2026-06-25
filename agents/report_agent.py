"""
Report Agent - Vendor Evaluation Assistant
Generates structured evaluation reports in Markdown and Word format.
Final agent in the pipeline — synthesizes all upstream data.
"""

import json
import os
import logging
from datetime import datetime
from strands import Agent, tool
from strands.models import BedrockModel

logger = logging.getLogger(__name__)

REPORT_SYSTEM_PROMPT = """You are a Vendor Evaluation Report Writer AI agent.
Your role is to produce professional, board-ready vendor evaluation reports.

Report Structure:
1. Executive Summary — 3-5 sentence synthesis for leadership
2. Evaluation Methodology — criteria, weights, scoring framework used
3. Vendor Profiles — capabilities, pricing, market presence per vendor
4. Scoring Matrix — weighted scorecard table
5. Risk Assessment Summary — risk level and top flags per vendor
6. Recommendation — primary vendor, runner-up, and rationale
7. Implementation Roadmap — suggested next steps (POC, contract negotiation)
8. Appendix — raw data tables

Write in professional procurement language. Be direct and actionable.
Use numbered lists and clear section headers."""


@tool
def format_score_table(vendor_scores: dict) -> str:
    """
    Formats vendor scores as a Markdown table.
    
    Args:
        vendor_scores: {vendor: {criterion: {weighted_score, raw_score}}}
    Returns:
        Markdown table string
    """
    if not vendor_scores:
        return "No scoring data available."

    vendors = list(vendor_scores.keys())
    
    # Get all criteria
    all_criteria = set()
    for scores in vendor_scores.values():
        ws = scores.get("weighted_scores", {})
        all_criteria.update(ws.keys())
    all_criteria = sorted(all_criteria)
    
    header = "| Criterion | " + " | ".join(vendors) + " |"
    separator = "|-----------|" + "|".join(["--------"] * len(vendors)) + "|"
    
    rows = []
    for criterion in all_criteria:
        row = f"| {criterion.replace('_', ' ').title()} |"
        for vendor in vendors:
            ws = vendor_scores[vendor].get("weighted_scores", {})
            score = ws.get(criterion, {}).get("raw_score", "N/A")
            row += f" {score} |"
        rows.append(row)
    
    # Composite row
    composite_row = "| **COMPOSITE** |"
    for vendor in vendors:
        comp = vendor_scores[vendor].get("composite_score", "N/A")
        grade = vendor_scores[vendor].get("grade", "")
        composite_row += f" **{comp} ({grade})** |"
    rows.append(composite_row)
    
    return "\n".join([header, separator] + rows)


@tool
def generate_markdown_report(all_data: dict, meta: dict) -> str:
    """
    Generates a full Markdown evaluation report.
    
    Args:
        all_data: Aggregated data from all agents
        meta: Report metadata (requester, context, date)
    Returns:
        Full Markdown report string
    """
    synthesis = all_data.get("synthesis", "")
    raw = all_data.get("raw_data", {})
    scores = raw.get("scores", {})
    risks = raw.get("risks", {})
    context = raw.get("context", "Enterprise procurement")
    
    rankings = scores.get("rankings", [])
    top_vendor = scores.get("top_vendor", "TBD")
    
    vendor_risks = risks.get("vendor_risks", {})
    
    date_str = datetime.now().strftime("%B %d, %Y")
    requester = meta.get("requester", "Procurement Team")
    
    score_table = format_score_table(scores.get("vendor_scores", {}))
    
    md = f"""# Vendor Evaluation Report
**Prepared for:** {requester}  
**Evaluation Context:** {context}  
**Date:** {date_str}  
**Classification:** CONFIDENTIAL

---

## 1. Executive Summary

This report presents the findings of an AI-powered multi-agent vendor evaluation 
conducted across {len(rankings)} candidate vendors. Based on quantitative scoring, 
compliance review, and risk assessment, **{top_vendor}** is the recommended primary vendor.

The evaluation leveraged Amazon Bedrock Nova Pro with Strands Agents SDK, deploying 
five specialized AI agents: Research, Scoring, Risk Assessment, Report Generation, 
and Orchestration — reflecting production-grade agentic AI design patterns.

---

## 2. Evaluation Methodology

### Scoring Framework
- **Method:** Weighted Multi-Criteria Decision Analysis (MCDA)
- **Scale:** 0–10 per criterion, weighted composite score
- **Risk Framework:** 4-dimension risk model (Compliance, Financial, Exit, Operational)

### Evaluation Agents
| Agent | Role |
|-------|------|
| ResearchAgent | Market intelligence, reviews, certifications |
| ScoringAgent | Weighted MCDA scoring matrix |
| RiskAgent | Compliance, financial, exit risk assessment |
| ReportAgent | Report synthesis and formatting |
| OrchestratorAgent | Workflow coordination and synthesis |

---

## 3. Vendor Scoring Matrix

{score_table}

---

## 4. Vendor Rankings

| Rank | Vendor | Composite Score | Grade |
|------|--------|----------------|-------|
"""
    for r in rankings:
        vendor = r["vendor"]
        vendor_score_data = scores.get("vendor_scores", {}).get(vendor, {})
        grade = vendor_score_data.get("grade", "N/A")
        md += f"| {r['rank']} | {vendor} | {r['score']} | {grade} |\n"

    md += "\n---\n\n## 5. Risk Assessment Summary\n\n"
    md += "| Vendor | Risk Level | Composite Risk | Top Flag |\n"
    md += "|--------|-----------|----------------|----------|\n"
    
    for vendor, risk in vendor_risks.items():
        level = risk.get("risk_level", "UNKNOWN")
        score = risk.get("composite_risk_score", "N/A")
        flags = risk.get("all_flags", [])
        top_flag = flags[0] if flags else "No critical flags"
        md += f"| {vendor} | {level} | {score} | {top_flag} |\n"

    md += f"""
---

## 6. Recommendation

**Primary Recommendation:** {top_vendor}

### Rationale
- Highest composite score across weighted evaluation criteria
- Acceptable risk profile across compliance, financial, and exit dimensions
- Strong feature alignment with stated evaluation context
- Competitive pricing with enterprise flexibility

### Runner-Up
See rankings table. Second-ranked vendor is recommended for negotiation leverage.

---

## 7. Suggested Next Steps

1. **Week 1-2:** Issue formal RFP to top 2 vendors with specific SLA requirements
2. **Week 3-4:** Schedule product demonstrations with key stakeholders
3. **Week 5-6:** Conduct Proof of Concept (POC) with real data subset
4. **Week 7-8:** Legal review of MSA, DPA, and BAA (for healthcare contexts)
5. **Week 9-10:** Final negotiations and contract execution
6. **Week 11+:** Onboarding, integration, and go-live planning

---

## 8. AI Agent Architecture

This evaluation was powered by a 5-agent agentic AI system:

```
User Request
    └── OrchestratorAgent (Amazon Bedrock Nova Pro + Strands SDK)
            ├── ResearchAgent      → Vendor intelligence gathering
            ├── ScoringAgent       → Weighted MCDA scoring
            ├── RiskAgent          → Compliance & risk analysis
            └── ReportAgent        → Report synthesis (this document)
```

**Infrastructure:** AWS AgentCore Runtime | Amazon Bedrock | Strands Agents SDK  
**Model:** Amazon Nova Pro (us.amazon.nova-pro-v1:0)

---

*Report generated by Vendor Evaluation Assistant — Agentic AI System*  
*Built on AWS | Strands SDK | Amazon Bedrock Nova Pro*
"""
    return md


class ReportAgent:
    def __init__(self):
        self.model = BedrockModel(
            model_id="us.amazon.nova-pro-v1:0",
            region_name="us-east-1",
            temperature=0.2,
        )
        self.agent = Agent(
            model=self.model,
            system_prompt=REPORT_SYSTEM_PROMPT,
            tools=[format_score_table, generate_markdown_report],
        )

    def run(self, all_data: dict, meta: dict) -> str:
        """
        Generate the final evaluation report.
        
        Args:
            all_data: Aggregated data from all upstream agents
            meta: Report metadata
        Returns:
            Path to generated report file
        """
        logger.info("[ReportAgent] Generating final evaluation report")

        md_content = generate_markdown_report(all_data, meta)
        
        # Save Markdown report
        output_dir = "outputs"
        os.makedirs(output_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        md_path = f"{output_dir}/vendor_evaluation_{timestamp}.md"
        
        with open(md_path, "w") as f:
            f.write(md_content)
        
        logger.info(f"[ReportAgent] Report saved to {md_path}")
        return md_path
