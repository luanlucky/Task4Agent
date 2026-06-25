import json
import pandas as pd
from scipy.stats import mcnemar
from src.agent import MathReasonAgent

# Initialize reasoning agent instance
agent = MathReasonAgent()

# Load held-out test dataset file
def load_test_dataset():
    with open("src/benchmark/test.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    return data

# Run evaluation on all test samples
def run_evaluation():
    test_data = load_test_dataset()
    record_list = []
    ps_correct_list = []
    cot_correct_list = []

    for item in test_data:
        q = item["question"]
        ground_truth = item["answer"]

        # Get prediction from Plan-and-Solve agent
        pred_ps, _ = agent.self_consistency_infer(q)
        # Get prediction from baseline CoT agent
        pred_cot = agent.cot_baseline(q)

        # Mark 1 = correct, 0 = wrong
        ps_correct = 1 if pred_ps == ground_truth else 0
        cot_correct = 1 if pred_cot == ground_truth else 0

        ps_correct_list.append(ps_correct)
        cot_correct_list.append(cot_correct)

        record_list.append({
            "question": q,
            "true_answer": ground_truth,
            "ps_prediction": pred_ps,
            "cot_prediction": pred_cot,
            "ps_is_correct": ps_correct,
            "cot_is_correct": cot_correct
        })
    df = pd.DataFrame(record_list)
    return df, ps_correct_list, cot_correct_list

# McNemar statistical significance test for paired results
def mcnemar_significance_test(ps_result_list, cot_result_list):
    contingency_table = [[0, 0], [0, 0]]
    for ps_res, cot_res in zip(ps_result_list, cot_result_list):
        contingency_table[ps_res][cot_res] += 1
    stat_value, p_value = mcnemar(contingency_table, exact=True)
    return contingency_table, stat_value, p_value

# Print complete evaluation report
def print_evaluation_report():
    df, ps_correct, cot_correct = run_evaluation()
    total_sample_count = len(df)
    ps_accuracy = sum(ps_correct) / total_sample_count
    cot_accuracy = sum(cot_correct) / total_sample_count
    table, stat, p = mcnemar_significance_test(ps_correct, cot_correct)

    print("===== Task4 Evaluation Report =====")
    print(f"Total test questions: {total_sample_count}")
    print(f"Plan-and-Solve + Self-Consistency Accuracy: {ps_accuracy:.2%}")
    print(f"Zero-shot CoT Baseline Accuracy: {cot_accuracy:.2%}")
    print("\nMcNemar Test Result:")
    print(f"Contingency Table [ps_result][cot_result]: {table}")
    print(f"P-value = {p:.4f}")
    if p < 0.05:
        print("Conclusion: Two reasoning methods have statistically significant difference")
    else:
        print("Conclusion: No significant difference between two methods")
    print("\nDetailed prediction records for each question:")
    print(df)
    return df

if __name__ == "__main__":
    print_evaluation_report()
