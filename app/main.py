
from app.router.executor import execute_query


if __name__ == "__main__":

    query = input("\nEnter your question: ")

    try:
        result = execute_query(query)

        print("\n========== ADAPTIVE AI RESULT ==========")

        print("Task:", result["task"])
        print("Selected Model:", result["selected_model"])
        print("Actual Model:", result["actual_model"])
        print("Fallback Used:", result["fallback_used"])

        print("\nResponse:")
        print(result["response"])

        print("\nRouting Reason:", result["reason"])

    except RuntimeError as error:
        print("\n[Adaptive AI Error]", error)
