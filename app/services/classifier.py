from typing import Any, Dict, List


class KpiClassifier:
    """
    Rule-based KPI classifier
    """

    def __init__(self):
        self.keywords = {
            'process': [
                'compliance', 'reconciliation', 'documented', 'assessment',
                'monitoring', 'screening', 'evaluation', 'time', 'door',
                'wait', 'appointment', 'registration', 'checked', 'verified',
                'percentage', 'rate of', 'proportion'
            ],
            'outcome': [
                'rate', 'infection', 'error', 'mortality', 'morbidity',
                'complication', 'readmission', 'falls', 'sepsis', 'injury',
                'pneumonia', 'utis', 'clabsi', 'cauti', 'vae', 'ssi',
                'death', 'adverse', 'reaction', 'transfusion', 'survival',
                'per 1000', 'per 100', 'incidence'
            ],
            'exposure': [
                'days', 'volume', 'encounters', 'ventilator', 'central line',
                'catheter', 'patient', 'inpatient', 'census', 'bed',
                'visits', 'admissions', 'discharges', 'procedures',
                'denominator', 'total number'
            ],
            'confounder': [
                'patient load', 'inpatient days', 'acuity', 'severity',
                'case mix', 'demographics', 'age', 'comorbidity',
                'baseline', 'pre-existing', 'risk factors'
            ]
        }

    def classify(self, kpi: Dict[str, Any]) -> Dict[str, Any]:
        """
        Classify a single KPI
        """
        # Combine text fields
        full_text = f"{kpi.get('name', '')} {kpi.get('numerator', '')} {kpi.get('denominator', '')}".lower()

        scores = {}
        for category, keywords in self.keywords.items():
            score = sum(1 for keyword in keywords if keyword in full_text)
            scores[category] = score

        # Determine classification
        if max(scores.values()) == 0:
            classification = 'unknown'
            confidence = 0.0
        else:
            classification = max(scores, key=scores.get)
            total = sum(scores.values())
            confidence = scores[classification] / total if total > 0 else 0.0

        kpi['kpi_type'] = classification
        kpi['classification_confidence'] = min(confidence, 1.0)

        return kpi

    def batch_classify(self, kpis: List[Dict]) -> List[Dict]:
        """Classify multiple KPIs"""
        return [self.classify(kpi) for kpi in kpis]
