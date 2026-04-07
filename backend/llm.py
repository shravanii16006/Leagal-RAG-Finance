"""
Phase 3 - Step 3: LLM Connector
Sends prompts to Groq API and returns generated responses.
"""

import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

GROQ_MODEL = "llama-3.1-8b-instant"

client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def generate_response(prompt: str, model: str = GROQ_MODEL) -> str:
    """
    Send a prompt to Groq and return the generated text response.
    """
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0.2,
    )
    return response.choices[0].message.content


if __name__ == "__main__":
    test_prompt = "In one sentence, what is SEBI?"
    print("Testing Groq connection...")
    result = generate_response(test_prompt)
    print(f"Response: {result}")