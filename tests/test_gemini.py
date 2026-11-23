from src.utils.llm import get_llm

print("Initialising Gemini using our reusable module...")

try:
    llm = get_llm()

    print("Sending request to Gemini...")

    response = llm.invoke(
        "Explain what a tourist guide does in one sentence."
    )

    print("\nSUCCESS!")
    print("Gemini's response:")
    print(response.text)

except Exception as e:
    print("\nSomething went wrong.")
    print("Error:", type(e).__name__)
    print("Details:", str(e))