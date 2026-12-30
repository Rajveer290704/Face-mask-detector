
"""
MaskVision - Compliance Detection Module

Converts face mask classification predictions into
compliance statuses: SAFE, VIOLATION, or UNCERTAIN.
"""


class ComplianceDetector:

    SAFE = "SAFE"
    VIOLATION = "VIOLATION"
    UNCERTAIN = "UNCERTAIN"

    COMPLIANCE_RULES = {
        "with_mask": SAFE,
        "improper_mask": VIOLATION,
        "without_mask": VIOLATION,
        "uncertain": UNCERTAIN,
    }

    def __init__(self, confidence_threshold=0.60):
        self.confidence_threshold = confidence_threshold

    def evaluate(self, prediction):
        """
        Evaluate a mask prediction.

        Args:
            prediction (dict): Output from MaskPredictor.

        Returns:
            dict: Compliance status and prediction details.
        """

        if not isinstance(prediction, dict):
            raise TypeError("Prediction must be a dictionary.")

        class_name = prediction.get("class_name", "uncertain")
        confidence = float(prediction.get("confidence", 0.0))

        if not 0.0 <= confidence <= 1.0:
            raise ValueError("Confidence must be between 0 and 1.")

        if class_name not in self.COMPLIANCE_RULES:
            raise ValueError(f"Unknown prediction class: {class_name}")

        # Insufficient confidence must not produce a compliance decision.
        if (
            class_name == "uncertain"
            or confidence < self.confidence_threshold
        ):
            status = self.UNCERTAIN
            message = "Unable to determine compliance reliably."

        else:
            status = self.COMPLIANCE_RULES[class_name]

            if status == self.SAFE:
                message = "Face mask is being worn correctly."

            else:
                message = "Face mask compliance violation detected."

        return {
            "status": status,
            "class_name": class_name,
            "confidence": confidence,
            "message": message,
            "is_compliant": status == self.SAFE,
        }

    def evaluate_many(self, predictions):
        """
        Evaluate multiple face predictions.
        """

        return [
            self.evaluate(prediction)
            for prediction in predictions
        ]

    def get_summary(self, results):
        """
        Generate a compliance summary for multiple faces.
        """

        summary = {
            self.SAFE: 0,
            self.VIOLATION: 0,
            self.UNCERTAIN: 0,
            "total_faces": len(results),
        }

        for result in results:
            status = result.get("status")

            if status in summary:
                summary[status] += 1

        summary["compliance_rate"] = (
            summary[self.SAFE] / summary["total_faces"] * 100
            if summary["total_faces"] > 0
            else 0.0
        )

        return summary


if __name__ == "__main__":

    detector = ComplianceDetector()

    sample_predictions = [
        {"class_name": "with_mask", "confidence": 0.96},
        {"class_name": "improper_mask", "confidence": 0.89},
        {"class_name": "without_mask", "confidence": 0.94},
        {"class_name": "uncertain", "confidence": 0.45},
    ]

    results = detector.evaluate_many(sample_predictions)

    print("\nMASKVISION COMPLIANCE REPORT")
    print("-" * 45)

    for index, result in enumerate(results, start=1):
        print(f"\nFace {index}")
        print(f"Class      : {result['class_name']}")
        print(f"Confidence : {result['confidence']:.2%}")
        print(f"Status     : {result['status']}")
        print(f"Message    : {result['message']}")

    print("\nCOMPLIANCE SUMMARY")
    print("-" * 45)

    summary = detector.get_summary(results)

    for key, value in summary.items():
        print(f"{key}: {value}")
