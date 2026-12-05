import unittest

import pandas as pd

from hydroponic_monitor.validation import audit_dataset, audit_report_markdown


class AuditTests(unittest.TestCase):
    def test_empty_schema_audit_reports_missing_requirements_without_inventing_data(self):
        frame = pd.DataFrame(columns=["timestamp", "plant_id", "ph"])
        report = audit_dataset(frame, source_name="empty schema.csv")

        self.assertEqual(report["rows"], 0)
        self.assertEqual(report["sensor_variables"], [])
        self.assertIn("No numeric sensor columns", "\n".join(report["limitations"]))
        self.assertFalse(report["forecasting_supported"])
        self.assertFalse(report["faults_naturally_labeled"])
        self.assertIn("No numeric growth/measurement target", "\n".join(report["limitations"]))
        self.assertIn("exploratory analysis only", audit_report_markdown(report))

if __name__ == "__main__":
    unittest.main()
