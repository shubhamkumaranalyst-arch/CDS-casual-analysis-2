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

loader = KpiLoader()
classifier = KpiClassifier()
causal_engine: CausalGraphEngine | None = None
simulation_engine: SimulationEngine | None = None
decision_engine: DecisionEngine | None = None
governance_engine: GovernanceIntelligence | None = None
kpi_registry: Dict[str, Dict[str, Any]] = {}
llm = LlmExplainer()


@router.post('/load-kpis')
async def load_kpis(json_file: UploadFile = None, excel_file: UploadFile = None):
    global causal_engine, simulation_engine, decision_engine, governance_engine, kpi_registry

    kpis = []
    tmp_files = []
    try:
        if json_file:
            with tempfile.NamedTemporaryFile(delete=False, suffix='.json') as tmp:
                tmp.write(await json_file.read())
                tmp_files.append(tmp.name)
            kpis.extend(loader.load_json(tmp_files[-1]))

        if excel_file:
            with tempfile.NamedTemporaryFile(delete=False, suffix='.xlsx') as tmp:
                tmp.write(await excel_file.read())
                tmp_files.append(tmp.name)
            kpis.extend(loader.load_excel(tmp_files[-1]))

        classified_kpis = classifier.batch_classify(kpis)
        causal_engine = CausalGraphEngine()
        graph = causal_engine.build_graph(classified_kpis)

        kpi_registry = {item['kpi_id']: item for item in classified_kpis}
        simulation_engine = SimulationEngine(graph, kpi_registry)
        decision_engine = DecisionEngine(kpi_registry, graph)
        governance_engine = GovernanceIntelligence(kpi_registry, graph)

        return {
            'status': 'success',
            'kpis_loaded': len(classified_kpis),
            'grouped_systems': causal_engine.serialize().get('grouped_systems', {}),
            'sample_kpis': classified_kpis[:5],
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        for path in tmp_files:
            try:
                os.remove(path)
            except OSError:
                pass


@router.get('/causal-graph')
async def get_causal_graph():
    if causal_engine is None:
        raise HTTPException(status_code=400, detail='KPIs not loaded')
    return causal_engine.serialize()


@router.post('/simulate')
async def run_simulation(request: Dict[str, Any]):
    if simulation_engine is None:
        raise HTTPException(status_code=400, detail='KPIs not loaded')

    changes = request.get('changes', {})
    if not isinstance(changes, dict):
        raise HTTPException(status_code=400, detail='changes must be a key-value object of KPI deltas')

    try:
        result = simulation_engine.simulate(changes)
        return {
            'affected_kpis': result.get('affected_kpis', []),
            'causal_paths': result.get('causal_paths', []),
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post('/goal-simulate')
async def goal_simulate(payload: Dict[str, Any]):
    if simulation_engine is None or decision_engine is None:
        raise HTTPException(status_code=400, detail='KPIs not loaded')

    goal = payload.get('goal', {})
    if not isinstance(goal, dict) or not goal:
        raise HTTPException(status_code=400, detail='goal must be a non-empty object: {"KPI_ID": target_change}')

    try:
        goal_result = simulation_engine.infer_goal_changes(goal)
        return decision_engine.build_goal_decision(goal_result)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post('/decision')
async def get_decision(payload: Dict[str, Any]):
    if decision_engine is None:
        raise HTTPException(status_code=400, detail='KPIs not loaded')

    simulation_result = {'affected_kpis': payload.get('affected_kpis', [])}
    try:
        return decision_engine.generate_decision(simulation_result)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post('/scenario')
async def scenario_simulation(payload: Dict[str, Any]):
    if simulation_engine is None or decision_engine is None:
        raise HTTPException(status_code=400, detail='KPIs not loaded')

    query = payload.get('query', '')
    if not isinstance(query, str) or not query.strip():
        raise HTTPException(status_code=400, detail='query must be a non-empty string')

    try:
        intent = llm.extract_scenario_intent(query, kpi_registry)
        suggested_changes = intent.get('suggested_changes', {})

        validated_changes = {
            kpi_id: value
            for kpi_id, value in suggested_changes.items()
            if kpi_id in kpi_registry and isinstance(value, (int, float))
        }

        simulation = simulation_engine.simulate(validated_changes)
        decision = decision_engine.generate_decision({'affected_kpis': simulation.get('affected_kpis', [])})
        explanation = llm.explain_scenario(
            {
                'scenario': query,
                'interpreted_changes': validated_changes,
                'simulation': simulation,
                'decision': decision,
            }
        )

        return {
            'scenario': query,
            'interpreted_changes': validated_changes,
            'simulation': simulation,
            'decision': decision,
            'explanation': explanation,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post('/explain')
async def get_explanation(context: Dict[str, Any]):
    explanation_type = context.get('type', 'simulation')

    explain_payload = {
        'kpi_id': context.get('kpi_id', ''),
        'affected_kpis': context.get('affected_kpis', []),
        'root_causes': context.get('root_causes', []),
        'recommended_actions': context.get('recommended_actions', []),
    }

    try:
        if explanation_type == 'simulation':
            explanation = llm.explain_simulation(explain_payload)
        elif explanation_type == 'decision':
            explanation = llm.explain_decision(explain_payload)
        elif explanation_type == 'governance':
            explanation = llm.explain_governance(explain_payload)
        else:
            raise HTTPException(status_code=400, detail='Invalid explanation type')

        return {'explanation': explanation}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get('/governance')
async def get_governance_status():
    if governance_engine is None:
        raise HTTPException(status_code=400, detail='KPIs not loaded')

    try:
        compliance = governance_engine.check_compliance()
        violations = governance_engine.flag_violations()
        return {
            'compliance': compliance,
            'violations': violations,
            'causal_impact': compliance.get('causal_impact', {}),
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get('/health')
async def health_check():
    return {'status': 'ok'}
