import os
from dotenv import load_dotenv
from openai import OpenAI

# LOAD ENV HERE
load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def ask_llm(context, query):
    prompt = f"""
    You are analyzing customer reviews.

    Reviews:
    {context}

    Question:
    {query}

    Give bullet point insights.
    """

    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content