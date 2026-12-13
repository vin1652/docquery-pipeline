
import asyncio
import time

from llm_service import answer_question_async


async def main():
    document = """
    The company was founded in 2010.
    It has 250 employees.
    Its headquarters are in Toronto.
    """

    questions = [
        "When was the company founded?",
        "How many employees does it have?",
        "Where is its headquarters?",
    ]

    start = time.perf_counter()

    answers = await asyncio.gather(
        *[
            answer_question_async(document, question)
            for question in questions
        ]
    )

    elapsed = time.perf_counter() - start

    for question, answer in zip(questions, answers):
        print(f"\nQuestion: {question}")
        print(f"Answer: {answer}")

    print(f"\nTotal time: {elapsed:.2f} seconds")


asyncio.run(main())
