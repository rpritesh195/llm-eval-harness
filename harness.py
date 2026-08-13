import argparse
import sys
from runner import load_dataset, load_systems, run_system
from scorers import SCORERS
from evaluator import evaluate
from report import to_markdown, save_run
from gate import compare

def run_cmd(args):
    dataset = load_dataset()
    systems = load_systems()
    
    if args.system not in systems:
        print(f"Error: System '{args.system}' not found in systems.json")
        sys.exit(1)
        
    print(f"Running {args.system}...")
    preds = run_system(args.system, systems[args.system], dataset)
    
    print("Evaluating...")
    eval_res = evaluate(preds, list(SCORERS.keys()))
    
    report_md = to_markdown(eval_res, args.system)
    print("\n" + report_md + "\n")
    
    out_path = save_run(args.system, eval_res)
    print(f"Saved run to {out_path}")

def gate_cmd(args):
    dataset = load_dataset()
    systems = load_systems()
    
    for sys_name in [args.baseline, args.candidate]:
        if sys_name not in systems:
            print(f"Error: System '{sys_name}' not found.")
            sys.exit(1)
            
    print(f"Running baseline: {args.baseline}")
    base_preds = run_system(args.baseline, systems[args.baseline], dataset)
    base_eval = evaluate(base_preds, list(SCORERS.keys()))
    
    print(f"Running candidate: {args.candidate}")
    cand_preds = run_system(args.candidate, systems[args.candidate], dataset)
    cand_eval = evaluate(cand_preds, list(SCORERS.keys()))
    
    result = compare(base_eval, cand_eval)
    
    print(f"\nGate Result: {'PASS' if result['passed'] else 'FAIL'}")
    print(result['reason'])
    
    if not result['passed']:
        sys.exit(1)

def list_cmd(args):
    systems = load_systems()
    print("Available Systems:")
    for k in systems.keys():
        print(f"  - {k}")
        
    print("\nAvailable Scorers:")
    for k in SCORERS.keys():
        print(f"  - {k}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLM Evaluation Harness")
    subparsers = parser.add_subparsers(dest="command", required=True)
    
    run_parser = subparsers.add_parser("run", help="Run a system and evaluate")
    run_parser.add_argument("--system", required=True, help="System name")
    
    gate_parser = subparsers.add_parser("gate", help="Run a regression gate")
    gate_parser.add_argument("--baseline", required=True, help="Baseline system")
    gate_parser.add_argument("--candidate", required=True, help="Candidate system")
    
    list_parser = subparsers.add_parser("list", help="List systems and scorers")
    
    args = parser.parse_args()
    
    if args.command == "run":
        run_cmd(args)
    elif args.command == "gate":
        gate_cmd(args)
    elif args.command == "list":
        list_cmd(args)
