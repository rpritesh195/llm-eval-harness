import sys
from evaluator import evaluate
from runner import load_dataset, load_systems, run_system
from scorers import SCORERS

def compare(baseline: dict, candidate: dict, metric='composite', min_delta=0.0) -> dict:
    """Return {passed: bool, baseline: float, candidate: float, delta: float, metric, reason}.
    passed = (candidate - baseline) >= min_delta (default 0.0 => must not regress)."""
    
    base_val = baseline.get("aggregate", {}).get(metric, 0.0)
    cand_val = candidate.get("aggregate", {}).get(metric, 0.0)
    
    delta = cand_val - base_val
    passed = delta >= min_delta
    
    reason = f"Candidate ({cand_val:.3f}) vs Baseline ({base_val:.3f}) | Delta = {delta:.3f} >= {min_delta}"
    
    return {
        "passed": passed,
        "baseline": base_val,
        "candidate": cand_val,
        "delta": delta,
        "metric": metric,
        "reason": reason
    }

def main():
    """CLI: run baseline system + candidate system, evaluate both, compare on 'composite'.
    Print the comparison. sys.exit(0) if passed else sys.exit(1) — so it works as a CI gate."""
    
    dataset = load_dataset()
    systems = load_systems()
    
    baseline_name = "baseline_v1"
    candidate_name = "candidate_v2"
    
    print(f"Running baseline: {baseline_name}")
    base_preds = run_system(baseline_name, systems[baseline_name], dataset)
    base_eval = evaluate(base_preds, list(SCORERS.keys()))
    
    print(f"Running candidate: {candidate_name}")
    cand_preds = run_system(candidate_name, systems[candidate_name], dataset)
    cand_eval = evaluate(cand_preds, list(SCORERS.keys()))
    
    result = compare(base_eval, cand_eval, metric='composite', min_delta=0.0)
    
    print(f"\nGate Result: {'PASS' if result['passed'] else 'FAIL'}")
    print(result['reason'])
    
    if not result['passed']:
        sys.exit(1)
    else:
        sys.exit(0)

if __name__ == "__main__":
    main()
