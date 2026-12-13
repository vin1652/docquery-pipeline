
import os

from dotenv import load_dotenv
from groq import Groq, AsyncGroq

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

if not GROQ_API_KEY:
    raise RuntimeError("GROQ_API_KEY is missing from your .env file")

# Synchronous client
client = Groq(api_key=GROQ_API_KEY)

# Asynchronous client
async_client = AsyncGroq(api_key=GROQ_API_KEY)


def answer_question(document_text: str, question: str) -> str:
    """Answer a question using the supplied document as context."""

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "user",
                "content": (
                    "Answer the question using only the information in the "
                    "document below. If the document doesn't contain enough "
                    "information, say so. Be concise.\n\n"
                    f"DOCUMENT:\n{document_text}\n\n"
                    f"QUESTION:\n{question}"
                ),
            }
        ],
        reasoning_effort="low",
        max_completion_tokens=256,
    )

    answer = response.choices[0].message.content

    if not answer:
        raise RuntimeError("The LLM returned an empty answer")

    return answer.strip()


async def answer_question_async(document_text: str, question: str) -> str:
    """Asynchronously answer a question using the supplied document."""

    response = await async_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "user",
                "content": (
                    "Answer the question using only the information in the "
                    "document below. If the document doesn't contain enough "
                    "information, say so. Be concise.\n\n"
                    f"DOCUMENT:\n{document_text}\n\n"
                    f"QUESTION:\n{question}"
                ),
            }
        ],
        reasoning_effort="low",
        max_completion_tokens=256,
    )

    answer = response.choices[0].message.content

    if not answer:
        raise RuntimeError("The LLM returned an empty answer")

    return answer.strip()
