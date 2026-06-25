import re

class MathReasonAgent:
    def __init__(self):
        # Initialize agent without LLM API
        pass

    # Generate Plan-and-Solve prompt template
    def plan_solve_prompt(self, question: str) -> str:
        template = """
        Solve the math problem with 3 fixed steps:
        1. Split the problem into independent sub-problems
        2. Calculate each sub-problem step by step
        3. Combine all sub-results to get final number
        Output rule: Last line must be "Final Answer: [number]"
        Question: {question}
        """
        return template.format(question=question)

    # Extract target number from reasoning text
    def extract_final_number(self, text: str):
        match = re.search(r"Final Answer:\s*(\d+)", text)
        if match:
            return int(match.group(1))
        return None

    # Local mock reasoning output, no external API call
    def mock_reason_text(self, question: str):
        if "15 chickens" in question:
            return """
            Step 1: Total ducks = 15 * 2 = 30
            Step 2: Remaining ducks = 30 - 12 = 18
            Final Answer: 18
            """
        elif "exercise books" in question:
            return """
            Step 1: Total books = 10 * 4 = 40
            Step 2: Remaining books = 40 - 25 = 15
            Final Answer: 15
            """
        elif "running track" in question:
            return """
            Step 1: Running distance = 400 * 5 = 2000
            Step 2: Total distance = 2000 + 200 = 2200
            Final Answer: 2200
            """
        elif "boxes of apples" in question:
            return """
            Step 1: Total apples = 12 * 8 = 96
            Step 2: Remaining apples = 96 - 35 = 61
            Final Answer: 61
            """
        elif "saves 5 dollars" in question:
            return """
            Step 1: Total savings = 5 * 9 = 45
            Step 2: Remaining money = 45 - 22 = 23
            Final Answer: 23
            """
        elif "bags of rice" in question:
            return """
            Step 1: Transported rice = 6 * 7 = 42
            Step 2: Total rice bags = 42 + 18 = 60
            Final Answer: 60
            """
        else:
            return "Final Answer: 0"

    # Self-Consistency: Generate multiple paths and vote majority answer
    def self_consistency_infer(self, question: str, sample_times=3):
        answer_candidates = []
        all_reason_paths = []

        for _ in range(sample_times):
            reasoning = self.mock_reason_text(question)
            all_reason_paths.append(reasoning)
            num = self.extract_final_number(reasoning)
            if num is not None:
                answer_candidates.append(num)

        if len(answer_candidates) == 0:
            return None, all_reason_paths
        # Majority voting logic
        majority_result = max(set(answer_candidates), key=answer_candidates.count)
        return majority_result, all_reason_paths

    # Baseline Zero-shot CoT inference
    def cot_baseline(self, question: str):
        reasoning = self.mock_reason_text(question)
        return self.extract_final_number(reasoning)
