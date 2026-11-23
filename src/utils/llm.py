from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

# Load environment variables from .env
load_dotenv()


def get_llm():
    """
    Initialise and return our Gemini language model.
    """

    model = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        request_timeout=60,
        max_retries=0
    )

    return model