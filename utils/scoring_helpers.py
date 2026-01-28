def coverage_to_weight(coverage: str) -> float:
    # For future scoring or ordering if needed
    return {"low": 1.0, "medium": 0.6, "high": 0.2}.get(coverage, 0.5)
