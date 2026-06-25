from src.agent import MathReasonAgent

if __name__ == "__main__":
    agent = MathReasonAgent()
    # Demo test question
    demo_question = "A farm has 15 chickens. The number of ducks is twice the number of chickens. 12 ducks are sold. How many ducks are left?"
    print("=== Demo Question ===")
    print(demo_question)
    print("\n=== Plan-and-Solve + Self-Consistency Reason Paths ===")
    pred_ans, all_paths = agent.self_consistency_infer(demo_question, sample_times=3)
    # Print 3 independent reasoning paths
    for idx, path in enumerate(all_paths, 1):
        print(f"\nPath {idx}:\n{path}")
    print(f"\nMajority voting final answer: {pred_ans}")

    print("\n=== Baseline Zero-shot CoT Result ===")
    cot_pred = agent.cot_baseline(demo_question)
    print(f"CoT prediction answer: {cot_pred}")

    input("\nDemo finished, press Enter to exit")
