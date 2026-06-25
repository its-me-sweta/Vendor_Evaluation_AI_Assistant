"""
Orchestrator Agent - Vendor Evaluation Assistant
Coordinates all specialist agents and synthesizes final evaluation report.
Built with Strands Agents SDK + Amazon Bedrock Nova Pro
"""

import json
import logging
from strands import Agent
from strands.models import BedrockModel
from agents.research_agent import ResearchAgent
from agents.scoring_agent import ScoringAgent
from agents.risk_agent import RiskAgent
from agents.report_agent import ReportAgent

logger = logging.getLogger(__name__)


ORCHESTRATOR_SYSTEM_PROMPT = """You are the Vendor Evaluation Orchestrator for enterprise procurement decisions.
Your role is to coordinate specialist AI agents to evaluate vendors across multiple dimensions.

Workflow:
1. Parse vendor evaluation request and extract vendor list + evaluation criteria
2. Dispatch ResearchAgent to gather vendor intelligence per vendor
3. Send research data to ScoringAgent for quantitative scoring
4. Route scored vendors to RiskAgent for compliance + risk assessment
5. Aggregate all outputs and send to ReportAgent for final report generation
6. Return structured evaluation report to the user

Always ensure all agents complete before synthesizing the final report.
Respond in structured JSON when aggregating inter-agent results."""


class OrchestratorAgent:
    def __init__(self):
        self.model = BedrockModel(
            model_id="us.amazon.nova-pro-v1:0",
            region_name="us-east-1",
            temperature=0.1,
        )
        self.agent = Agent(
            model=self.model,
            system_prompt=ORCHESTRATOR_SYSTEM_PROMPT,
            tools=[self._dispatch_research, self._dispatch_scoring,
                   self._dispatch_risk, self._dispatch_report],
        )
        self.research_agent = ResearchAgent()
        self.scoring_agent = ScoringAgent()
        self.risk_agent = RiskAgent()
        self.report_agent = ReportAgent()

    def _dispatch_research(self, vendors: list[str], criteria: dict) -> dict:
        """Dispatch ResearchAgent for each vendor."""
        logger.info(f"[Orchestrator] Dispatching research for {len(vendors)} vendors")
        results = {}
        for vendor in vendors:
            results[vendor] = self.research_agent.run(vendor, criteria)
        return results

    def _dispatch_scoring(self, research_data: dict, weights: dict) -> dict:
        """Dispatch ScoringAgent with research outputs."""
        logger.info("[Orchestrator] Dispatching scoring agent")
        return self.scoring_agent.run(research_data, weights)

    def _dispatch_risk(self, scored_vendors: dict) -> dict:
        """Dispatch RiskAgent for compliance & risk assessment."""
        logger.info("[Orchestrator] Dispatching risk assessment agent")
        return self.risk_agent.run(scored_vendors)

    def _dispatch_report(self, all_data: dict, request_meta: dict) -> str:
        """Dispatch ReportAgent to generate final PDF/Word report."""
        logger.info("[Orchestrator] Dispatching report generation agent")
        return self.report_agent.run(all_data, request_meta)

    def evaluate(self, request: dict) -> dict:
        """
        Main entry point for vendor evaluation.
        
        Args:
            request: {
                "vendors": ["VendorA", "VendorB"],
                "criteria": {"price": 0.3, "security": 0.3, "support": 0.2, "integration": 0.2},
                "context": "Cloud EHR platform for 500-bed hospital",
                "requester": "Procurement Team"
            }
        Returns:
            Full evaluation report dict
        """
        logger.info(f"[Orchestrator] Starting evaluation for vendors: {request.get('vendors')}")

        vendors = request["vendors"]
        criteria = request.get("criteria", {})
        weights = request.get("weights", {k: 1/len(criteria) for k in criteria})
        context = request.get("context", "")

        # Step 1: Research
        research_data = self._dispatch_research(vendors, criteria)

        # Step 2: Scoring
        scored_vendors = self._dispatch_scoring(research_data, weights)

        # Step 3: Risk Assessment
        risk_data = self._dispatch_risk(scored_vendors)

        # Step 4: Aggregate + synthesize with LLM
        aggregated = {
            "research": research_data,
            "scores": scored_vendors,
            "risks": risk_data,
            "context": context,
        }

        synthesis_prompt = f"""
        Synthesize the following vendor evaluation data into a final recommendation:
        {json.dumps(aggregated, indent=2)}
        
        Provide:
        1. Executive Summary (2-3 sentences)
        2. Top recommended vendor with justification
        3. Risk flags for each vendor
        4. Final ranking table
        Return as structured JSON.
        """
        synthesis = self.agent(synthesis_prompt)

        # Step 5: Generate Report
        report_path = self._dispatch_report(
            {"synthesis": str(synthesis), "raw_data": aggregated},
            {"requester": request.get("requester"), "context": context}
        )

        return {
            "status": "completed",
            "recommended_vendor": scored_vendors.get("top_vendor"),
            "synthesis": str(synthesis),
            "report_path": report_path,
            "scores": scored_vendors,
            "risks": risk_data,
        }
