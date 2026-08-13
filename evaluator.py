from scorers import SCORERS
import runner

def evaluate(predictions: list[dict], scorer_names: list[str]) -> dict:
    """For each prediction row, run each named scorer.
    Return {
      'per_item': [ {id, tags, scores:{scorer:score}} , ... ],
      'aggregate': {scorer: mean_score, ...},
      'by_tag': {tag: {scorer: mean_score}},
      'n': int
    }"""
    
    per_item = []
    
    agg_totals = {name: 0.0 for name in scorer_names}
    tag_totals = {}
    tag_counts = {}
    n = len(predictions)
    
    for row in predictions:
        pred_text = row.get("prediction", "")
        ref_text = row.get("reference", "")
        tags = row.get("tags", [])
        
        scores = {}
        for name in scorer_names:
            scorer_fn = SCORERS[name]
            score = scorer_fn(pred_text, ref_text)
            scores[name] = score
            agg_totals[name] += score
            
            for tag in tags:
                if tag not in tag_totals:
                    tag_totals[tag] = {sn: 0.0 for sn in scorer_names}
                    tag_counts[tag] = 0
                tag_totals[tag][name] += score
                
        for tag in tags:
            tag_counts[tag] += 1
            
        per_item.append({
            "id": row["id"],
            "tags": tags,
            "scores": scores
        })
        
    aggregate = {}
    if n > 0:
        for name in scorer_names:
            aggregate[name] = agg_totals[name] / n
            
        aggregate["composite"] = sum(aggregate.values()) / len(scorer_names)
        
    by_tag = {}
    for tag, counts in tag_counts.items():
        if counts > 0:
            by_tag[tag] = {}
            for name in scorer_names:
                by_tag[tag][name] = tag_totals[tag][name] / counts
            by_tag[tag]["composite"] = sum(by_tag[tag].values()) / len(scorer_names)

    return {
        "per_item": per_item,
        "aggregate": aggregate,
        "by_tag": by_tag,
        "n": n
    }

if __name__ == "__main__":
    systems = runner.load_systems()
    dataset = runner.load_dataset()
    system_name = "baseline_v1"
    
    predictions = runner.run_system(system_name, systems[system_name], dataset)
    eval_result = evaluate(predictions, list(SCORERS.keys()))
    
    print("Aggregate Scores:")
    for k, v in eval_result["aggregate"].items():
        print(f"  {k:20}: {v:.3f}")
        
    print("\nBy Tag Scores:")
    for tag, scores in eval_result["by_tag"].items():
        print(f"  {tag}:")
        for k, v in scores.items():
            print(f"    {k:18}: {v:.3f}")
