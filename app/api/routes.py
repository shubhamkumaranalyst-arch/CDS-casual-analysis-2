import os
import tempfile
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
causal_engine: CausalGraphEngine | None = None
simulation_engine: SimulationEngine | None = None
decision_engine: DecisionEngine | None = None
governance_engine: GovernanceIntelligence | None = None
llm = LlmExplainer()


@router.post('/load-kpis')
async def load_kpis(json_file: UploadFile = None, excel_file: UploadFile = None):
    """Load KPIs, classify, build causal DAG, and initialize engines."""
    global causal_engine, simulation_engine, decision_engine, governance_engine

    kpis = []
    tmp_files = []

    try:
        if json_file:
            content = await json_file.read()
            with tempfile.NamedTemporaryFile(delete=False, suffix='.json') as tmp:
                tmp.write(content)
                tmp_files.append(tmp.name)
            kpis.extend(loader.load_json(tmp_files[-1]))

        if excel_file:
            content = await excel_file.read()
            with tempfile.NamedTemporaryFile(delete=False, suffix='.xlsx') as tmp:
                tmp.write(content)
                tmp_files.append(tmp.name)
            kpis.extend(loader.load_excel(tmp_files[-1]))

        classified_kpis = classifier.batch_classify(kpis)

        causal_engine = CausalGraphEngine()
        causal_engine.build_graph(classified_kpis)

        kpis_dict = {kpi['kpi_id']: kpi for kpi in classified_kpis}
        graph = causal_engine.get_graph()

        simulation_engine = SimulationEngine(graph, kpis_dict)
        decision_engine = DecisionEngine(kpis_dict, graph)
        governance_engine = GovernanceIntelligence(kpis_dict, graph)

        return {
            'status': 'success',
            'kpis_loaded': len(classified_kpis),
            'grouped_systems': causal_engine.serialize().get('grouped_systems', {}),
            'sample_kpis': classified_kpis[:5],
        }

    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        for file_path in tmp_files:
            try:
                os.remove(file_path)
            except OSError:
                pass


@router.get('/causal-graph')
async def get_causal_graph():
    """Get causal graph nodes, edges, and grouped systems."""
    if causal_engine is None:
        raise HTTPException(status_code=400, detail='KPIs not loaded')

    return causal_engine.serialize()


@router.post('/simulate')
async def run_simulation(request: Dict[str, Any]):
    """Run intervention simulation and return affected KPIs + causal paths."""
    if simulation_engine is None:
        raise HTTPException(status_code=400, detail='KPIs not loaded')

    changes = request.get('changes', {})
    try:
        result = simulation_engine.simulate(changes)
        return {
            'changes': result['changes'],
            'affected_kpis': result['affected_kpis'],
            'causal_paths': result['causal_paths'],
            'contributions': result['contributions'],
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post('/decision')
async def get_decision(simulation_result: Dict[str, Any]):
    """Return causal root causes, chains, and actions."""
    if decision_engine is None:
        raise HTTPException(status_code=400, detail='KPIs not loaded')

    try:
        return decision_engine.generate_decision(simulation_result)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post('/explain')
async def get_explanation(context: Dict[str, Any]):
    """Generate structured causal explanation using Ollama only."""
    explanation_type = context.get('type', 'simulation')

    try:
        if explanation_type == 'simulation':
            explanation = llm.explain_simulation(context)
        elif explanation_type == 'decision':
            explanation = llm.explain_decision(context)
        elif explanation_type == 'governance':
            explanation = llm.explain_governance(context)
        else:
            raise ValueError('Invalid explanation type')

        return {'explanation': explanation}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get('/governance')
async def get_governance_status():
    """Get compliance results linked to downstream causal risk impacts."""
    if governance_engine is None:
        raise HTTPException(status_code=400, detail='KPIs not loaded')

    try:
        compliance = governance_engine.check_compliance()
        violations = governance_engine.flag_violations()

        return {
            'compliance': compliance,
            'violations': violations,
            'risk_summary': {
                'high_risk': len([v for v in violations if v.get('risk_level') == 'high']),
                'medium_risk': len([v for v in violations if v.get('risk_level') == 'medium']),
                'low_risk': len([v for v in violations if v.get('risk_level') == 'low']),
            },
            'causal_impact': compliance.get('causal_impact', {}),
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get('/health')
async def health_check():
    return {'status': 'ok'}
