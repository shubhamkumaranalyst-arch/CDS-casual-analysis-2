from typing import Any, Dict

from fastapi import APIRouter, HTTPException, UploadFile

from services.causal_graph import CausalGraphEngine
from services.classifier import KpiClassifier
from services.decision import DecisionEngine
from services.governance import GovernanceIntelligence
from services.kpi_loader import KpiLoader
from services.llm import LlmExplainer
from services.simulation import SimulationEngine

router = APIRouter()

# Global state
loader = KpiLoader()
classifier = KpiClassifier()
causal_engine = None
simulation_engine = None
decision_engine = None
governance_engine = None
llm = LlmExplainer()


@router.post("/load-kpis")
async def load_kpis(json_file: UploadFile = None, excel_file: UploadFile = None):
    """Load KPIs from JSON and/or Excel"""
    global causal_engine, simulation_engine, decision_engine, governance_engine

    kpis = []

    try:
        if json_file:
            content = await json_file.read()
            with open("temp.json", "wb") as f:
                f.write(content)
            kpis.extend(loader.load_json("temp.json"))

        if excel_file:
            content = await excel_file.read()
            with open("temp.xlsx", "wb") as f:
                f.write(content)
            kpis.extend(loader.load_excel("temp.xlsx"))

        # Classify KPIs
        classified_kpis = classifier.batch_classify(kpis)

        # Build causal graph
        causal_engine = CausalGraphEngine()
        causal_engine.build_graph(classified_kpis)

        # Initialize other engines
        kpis_dict = {kpi['kpi_id']: kpi for kpi in classified_kpis}
        simulation_engine = SimulationEngine(causal_engine.get_graph(), kpis_dict)
        decision_engine = DecisionEngine(kpis_dict)
        governance_engine = GovernanceIntelligence(kpis_dict)

        return {
            'status': 'success',
            'kpis_loaded': len(classified_kpis),
            'sample_kpis': classified_kpis[:5]
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/causal-graph")
async def get_causal_graph():
    """Get causal graph nodes and edges"""
    if causal_engine is None:
        raise HTTPException(status_code=400, detail="KPIs not loaded")

    return causal_engine.serialize()


@router.post("/simulate")
async def run_simulation(request: Dict[str, Any]):
    """Run simulation with KPI changes"""
    if simulation_engine is None:
        raise HTTPException(status_code=400, detail="KPIs not loaded")

    changes = request.get('changes', {})

    try:
        result = simulation_engine.simulate(changes)
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/decision")
async def get_decision(simulation_result: Dict[str, Any]):
    """Get decision support from simulation"""
    if decision_engine is None:
        raise HTTPException(status_code=400, detail="KPIs not loaded")

    try:
        decision = decision_engine.generate_decision(simulation_result)
        return decision
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/explain")
async def get_explanation(context: Dict[str, Any]):
    """Get LLM explanation"""
    explanation_type = context.get('type', 'simulation')

    try:
        if explanation_type == 'simulation':
            explanation = llm.explain_simulation(context)
        elif explanation_type == 'decision':
            explanation = llm.explain_decision(context)
        elif explanation_type == 'governance':
            explanation = llm.explain_governance(context)
        else:
            raise ValueError("Invalid explanation type")

        return {'explanation': explanation}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/governance")
async def get_governance_status():
    """Get compliance and governance status"""
    if governance_engine is None:
        raise HTTPException(status_code=400, detail="KPIs not loaded")

    try:
        compliance = governance_engine.check_compliance()
        violations = governance_engine.flag_violations()

        return {
            'compliance': compliance,
            'violations': violations,
            'risk_summary': {
                'high_risk': len([v for v in violations if governance_engine.get_kpi_risk_level(v['kpi_id']) == 'high']),
                'medium_risk': len([v for v in violations if governance_engine.get_kpi_risk_level(v['kpi_id']) == 'medium']),
                'low_risk': len([v for v in violations if governance_engine.get_kpi_risk_level(v['kpi_id']) == 'low'])
            }
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/health")
async def health_check():
    """Health check"""
    return {'status': 'ok'}
