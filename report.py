import json
import os

def to_markdown(eval_result: dict, system_name: str) -> str:
    """Return a Markdown report: a summary table of aggregate scores, and a by-tag table."""
    lines = [f"# Evaluation Report: {system_name}", ""]
    
    lines.append("## Aggregate Scores")
    lines.append("| Metric | Score |")
    lines.append("|---|---|")
    for k, v in eval_result.get("aggregate", {}).items():
        lines.append(f"| {k} | {v:.3f} |")
        
    lines.append("")
    lines.append("## By Tag Scores")
    
    if not eval_result.get("by_tag"):
        lines.append("No tags found.")
    else:
        tags = list(eval_result["by_tag"].keys())
        metrics = list(eval_result["by_tag"][tags[0]].keys())
        
        header = "| Tag | " + " | ".join(metrics) + " |"
        sep = "|---|" + "|".join(["---"] * len(metrics)) + "|"
        lines.append(header)
        lines.append(sep)
        
        for tag, scores in eval_result["by_tag"].items():
            row = f"| {tag} | " + " | ".join(f"{scores.get(m, 0.0):.3f}" for m in metrics) + " |"
            lines.append(row)
            
    return "\n".join(lines)

def save_run(system_name: str, eval_result: dict, out_dir='runs') -> str:
    """Write runs/<system_name>.json (the full eval_result) and return the path."""
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{system_name}.json")
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(eval_result, f, indent=2)
    return out_path
