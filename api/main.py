"""
FastAPI Application - Vendor Evaluation Assistant
Exposes REST endpoints for the multi-agent evaluation pipeline.
"""

import logging
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
import uvicorn

from agents.orchestrator import OrchestratorAgent

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(name)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Vendor Evaluation Assistant",
    description="Multi-Agent AI System for Enterprise Vendor Procurement Evaluation",
    version="1.0.0",
    contact={"name": "Sweta Jha", "url": "https://community.aws/@swetajha"},
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

orchestrator = OrchestratorAgent()


class VendorEvaluationRequest(BaseModel):
    vendors: list[str] = Field(
        ...,
        min_items=2,
        max_items=10,
        description="List of vendor names to evaluate",
        example=["Salesforce", "HubSpot", "Microsoft Dynamics"],
    )
    criteria: dict[str, float] = Field(
        default={"features": 0.3, "security": 0.25, "support": 0.2, "value": 0.15, "integration": 0.1},
        description="Evaluation criteria with weights (must sum to ~1.0)",
    )
    context: str = Field(
        default="Enterprise software procurement",
        description="Business context for the evaluation",
        example="CRM platform for 200-person B2B sales team",
    )
    requester: Optional[str] = Field(default="Procurement Team", description="Requesting team/person")
    industry: Optional[str] = Field(default="general", description="Industry context for risk assessment")


class EvaluationResponse(BaseModel):
    status: str
    recommended_vendor: Optional[str]
    synthesis: str
    report_path: str
    scores: dict
    risks: dict


@app.get("/")
async def root():
    return {
        "service": "Vendor Evaluation Assistant",
        "version": "1.0.0",
        "agents": ["OrchestratorAgent", "ResearchAgent", "ScoringAgent", "RiskAgent", "ReportAgent"],
        "model": "Amazon Bedrock Nova Pro",
        "sdk": "Strands Agents SDK",
        "docs": "/docs",
    }


@app.get("/health")
async def health():
    return {"status": "healthy", "orchestrator": "ready"}


@app.post("/evaluate", response_model=EvaluationResponse, summary="Evaluate vendors")
async def evaluate_vendors(request: VendorEvaluationRequest):
    """
    Trigger multi-agent vendor evaluation pipeline.
    
    Workflow:
    1. OrchestratorAgent parses request and coordinates agents
    2. ResearchAgent gathers intelligence per vendor
    3. ScoringAgent applies weighted MCDA scoring
    4. RiskAgent performs compliance and risk assessment
    5. ReportAgent generates final evaluation report
    6. OrchestratorAgent synthesizes and returns results
    """
    logger.info(f"[API] Evaluation request received for {len(request.vendors)} vendors")
    
    try:
        result = orchestrator.evaluate({
            "vendors": request.vendors,
            "criteria": request.criteria,
            "weights": request.criteria,  # Same as criteria for MCDA
            "context": request.context,
            "requester": request.requester,
            "industry": request.industry,
        })
        
        return EvaluationResponse(
            status=result["status"],
            recommended_vendor=result.get("recommended_vendor"),
            synthesis=result.get("synthesis", ""),
            report_path=result.get("report_path", ""),
            scores=result.get("scores", {}),
            risks=result.get("risks", {}),
        )
    
    except Exception as e:
        logger.error(f"[API] Evaluation failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Evaluation pipeline error: {str(e)}")


@app.get("/agents/status", summary="Get agent pipeline status")
async def agent_status():
    """Returns status of all agents in the pipeline."""
    return {
        "pipeline": [
            {"agent": "OrchestratorAgent", "status": "active", "role": "Coordinates all agents"},
            {"agent": "ResearchAgent", "status": "active", "role": "Vendor intelligence gathering"},
            {"agent": "ScoringAgent", "status": "active", "role": "Weighted MCDA scoring"},
            {"agent": "RiskAgent", "status": "active", "role": "Compliance & risk assessment"},
            {"agent": "ReportAgent", "status": "active", "role": "Report generation"},
        ],
        "model": "us.amazon.nova-pro-v1:0",
        "runtime": "AWS AgentCore Runtime",
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
