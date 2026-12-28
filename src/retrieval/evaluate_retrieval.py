
from src.retrieval.retriever import retrieve_information


# =====================================================
# 1. NORMALIZE DESTINATION NAMES
# =====================================================

def normalize_name(name):

    name = name.lower().strip()

    # Remove alternative names in parentheses
    name = name.split("(")[0].strip()

    return name


# =====================================================
# 2. RETRIEVAL EVALUATION TEST CASES
# =====================================================

TEST_CASES = [

    {
        "question": "Suggest tourist destinations in South India.",
        "expected": [
            "Hampi",
            "Meenakshi Sundareswarar Temple",
            "Alleppey (Alappuzha) Backwaters",
            "Mysore Palace (Mysuru Palace)",
            "Charminar"
        ],
        "top_k": 5
    },

    {
        "question": "Which tourist destinations are located in Maharashtra?",
        "expected": [
            "Ajanta Caves",
            "Ellora Caves"
        ],
        "top_k": 5
    },

    {
        "question": "Which tourist destinations are located in Gujarat?",
        "expected": [
            "Rani-ki-Vav",
            "Statue of Unity"
        ],
        "top_k": 5
    },

    {
        "question": "Tell me about Hampi.",
        "expected": ["Hampi"],
        "top_k": 1
    },

    {
        "question": "Explain the history of Charminar.",
        "expected": ["Charminar"],
        "top_k": 1
    }
]


# =====================================================
# 3. EVALUATE ONE QUERY
# =====================================================

def evaluate_query(test_case):

    question = test_case["question"]

    expected = {
        normalize_name(name)
        for name in test_case["expected"]
    }

    top_k = test_case["top_k"]

    results = retrieve_information(
        query=question,
        top_k=top_k
    )

    retrieved = [
        result["destination"]
        for result in results
    ]

    retrieved_normalized = [
        normalize_name(name)
        for name in retrieved
    ]

    retrieved_set = set(retrieved_normalized)

    relevant_count = len(
        expected.intersection(retrieved_set)
    )

    # Precision@K
    precision = (
        relevant_count / len(retrieved)
        if retrieved else 0
    )

    # Recall@K
    recall = (
        relevant_count / len(expected)
        if expected else 0
    )

    # Reciprocal Rank
    reciprocal_rank = 0

    for rank, destination in enumerate(
        retrieved_normalized,
        start=1
    ):

        if destination in expected:
            reciprocal_rank = 1 / rank
            break

    return {
        "question": question,
        "expected": expected,
        "retrieved": retrieved,
        "precision": precision,
        "recall": recall,
        "reciprocal_rank": reciprocal_rank
    }


# =====================================================
# 4. RUN ALL EVALUATION TESTS
# =====================================================

def run_evaluation():

    print("\n========== RAG RETRIEVAL EVALUATION ==========")

    total_precision = 0
    total_recall = 0
    total_mrr = 0

    successful_tests = 0

    for number, test_case in enumerate(TEST_CASES, start=1):

        print(f"\n\nTEST CASE {number}")
        print("=" * 55)

        result = evaluate_query(test_case)

        print("Question:", result["question"])

        print("\nExpected destinations:")
        for destination in sorted(result["expected"]):
            print("-", destination)

        print("\nRetrieved destinations:")
        for destination in result["retrieved"]:
            print("-", destination)

        print("\nPrecision@K:", round(result["precision"], 4))
        print("Recall@K:", round(result["recall"], 4))
        print("Reciprocal Rank:", round(result["reciprocal_rank"], 4))

        if result["recall"] == 1:
            print("Test status: PASS")
            successful_tests += 1
        else:
            print("Test status: NEEDS IMPROVEMENT")

        total_precision += result["precision"]
        total_recall += result["recall"]
        total_mrr += result["reciprocal_rank"]

    # =================================================
    # 5. FINAL EVALUATION SUMMARY
    # =================================================

    total_tests = len(TEST_CASES)

    print("\n\n========== FINAL EVALUATION SUMMARY ==========")

    print("Total test cases:", total_tests)

    print("Successful test cases:", successful_tests)

    print(
        "Average Precision@K:",
        round(total_precision / total_tests, 4)
    )

    print(
        "Average Recall@K:",
        round(total_recall / total_tests, 4)
    )

    print(
        "Mean Reciprocal Rank (MRR):",
        round(total_mrr / total_tests, 4)
    )

    print(
        "Test completion rate:",
        f"{successful_tests}/{total_tests}"
    )

    print("\n========== EVALUATION COMPLETED ==========")


# =====================================================
# 6. MAIN
# =====================================================

if __name__ == "__main__":

    try:
        run_evaluation()

    except Exception as error:
        print("\nEvaluation error:", error)
