"""Example externally frozen task scorer. Communications code never sees labels.

Replace classify with a versioned classifier operating ONLY on reconstructed input.
Return correctness against independently supplied sample metadata target. Never let
this function receive sender outputs, prompts containing labels, or test tuning.
"""


def exact_decision(sample, reconstructed, parameters):
    # Example structured decision payload, not a learned semantic evaluator.
    target = sample.metadata["target"]
    predicted = reconstructed.get(parameters.get("decision_key", "decision"))
    return {"success": predicted == target, "predicted": predicted, "target": target}
