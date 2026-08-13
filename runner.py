import json
import os

def load_dataset(path='data/dataset.jsonl') -> list[dict]:
    dataset = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                dataset.append(json.loads(line))
    return dataset

def load_systems(path='systems.json') -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

STUB_ANSWERS = {
    "stub-small": {
        "lookup": "hash",
        "binary search": "O(n)",  # Intentional error for baseline
        "add two numbers": "def add(a,b): return a+b",
        "president": "Washington",
        "fox": "fox jumps"
    },
    "stub-large": {
        "lookup": "A hash map (hash table) provides O(1) average lookup time.",
        "binary search": "The time complexity of binary search is O(log n).",
        "add two numbers": "def add(a, b):\n    return a + b",
        "president": "George Washington was the first president.",
        "fox": "A quick brown fox jumps over a lazy dog."
    }
}

def predict(system: dict, input_text: str) -> str:
    """Render prompt_template, then 'call' the model.
    Default: deterministic stub — a small in-file dict of canned answers keyed by
    substring; 'stub-large' returns fuller/more-correct answers than 'stub-small'
    so candidate_v2 can measurably beat baseline_v1 (needed for the gate demo).
    If JUDGE/LLM provider=openai with key, a real call MAY be wired but is NOT required."""
    prompt = system.get("prompt_template", "{input}").replace("{input}", input_text)
    model = system.get("model", "stub-small")
    
    answers = STUB_ANSWERS.get(model, {})
    for key, ans in answers.items():
        if key.lower() in input_text.lower():
            return ans
            
    return "I do not know."

def run_system(system_name: str, system: dict, dataset: list[dict]) -> list[dict]:
    """Return list of {id, input, reference, prediction, tags}."""
    results = []
    for item in dataset:
        prediction = predict(system, item["input"])
        results.append({
            "id": item["id"],
            "input": item["input"],
            "reference": item["reference"],
            "prediction": prediction,
            "tags": item.get("tags", [])
        })
    return results

if __name__ == "__main__":
    systems = load_systems()
    dataset = load_dataset()
    system_name = "baseline_v1"
    
    print(f"Running {system_name} over dataset...")
    results = run_system(system_name, systems[system_name], dataset)
    for res in results:
        print(f"ID: {res['id']} | Prediction: {res['prediction']}")
