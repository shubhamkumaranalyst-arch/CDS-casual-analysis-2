import json
from typing import Any, Dict

import requests


class LlmExplainer:
    """
    LLM-based explanation using Ollama
    """

    def __init__(self, ollama_url: str = "http://ollama-mobius-sales.mobiusdtaas.ai/"):
        self.ollama_url = ollama_url
        self.model = "llama2"  # Or specify your model

    def explain_simulation(self, context: Dict[str, Any]) -> str:
        """
        Generate human-readable explanation of simulation results
        """
        prompt = self._build_simulation_prompt(context)
        return self._call_ollama(prompt)

    def explain_decision(self, context: Dict[str, Any]) -> str:
        """
        Generate explanation of decision support
        """
        prompt = self._build_decision_prompt(context)
        return self._call_ollama(prompt)

    def explain_governance(self, context: Dict[str, Any]) -> str:
        """
        Generate governance implications explanation
        """
        prompt = self._build_governance_prompt(context)
        return self._call_ollama(prompt)

    def _build_simulation_prompt(self, context: Dict) -> str:
        """Build prompt for simulation explanation"""
        changes = context.get('changes', {})
        affected = context.get('affected_kpis', [])

        prompt = f"""
Based on the following KPI simulation results, provide a concise explanation:

Changes Made:
{json.dumps(changes, indent=2)}

Affected KPIs (Top 3):
{json.dumps(affected[:3], indent=2)}

Please explain:
1. Why did these KPIs change?
2. What are the main drivers?
3. What operational implications exist?
Keep response to 3-4 sentences.
        """

        return prompt

    def _build_decision_prompt(self, context: Dict) -> str:
        """Build prompt for decision explanation"""
        drivers = context.get('drivers', [])
        recommendations = context.get('recommendations', [])

        prompt = f"""
Based on the following decision analysis, explain the recommended actions:

Key Drivers:
{json.dumps(drivers[:2], indent=2)}

Recommendations:
{json.dumps(recommendations[:2], indent=2)}

Explain:
1. What are the root causes?
2. What specific actions should be taken?
3. Who should own these actions?
Keep response concise (4-5 sentences).
        """

        return prompt

    def _build_governance_prompt(self, context: Dict) -> str:
        """Build prompt for governance explanation"""
        violations = context.get('violations', [])
        compliance_rate = context.get('compliance_rate', 0)

        prompt = f"""
Given these compliance violations and metrics:

Compliance Rate: {compliance_rate:.1%}
Violations:
{json.dumps(violations[:3], indent=2)}

Provide:
1. Risk assessment
2. Compliance implications
3. Recommended corrective actions
Keep to 3-4 sentences.
        """

        return prompt

    def _call_ollama(self, prompt: str) -> str:
        """Call Ollama LLM API"""
        try:
            headers = {"Content-Type": "application/json"}
            payload = {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "temperature": 0.3
            }

            response = requests.post(
                f"{self.ollama_url}api/generate",
                json=payload,
                headers=headers,
                timeout=30
            )

            if response.status_code == 200:
                return response.json().get('response', 'Unable to generate explanation')
            else:
                return f"Error calling Ollama: {response.status_code}"

        except Exception as e:
            return f"Error: {str(e)}"
