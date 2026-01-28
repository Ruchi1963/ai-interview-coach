import json
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="models/gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0.3
)

prompt = PromptTemplate(
    template=(
        "You are an expert interviewer.\n\n"
        "Provide concise feedback on the candidate's answer.\n\n"
        "Question: {question}\n"
        "Answer: {answer}\n"
        "Evaluation: {evaluation}\n\n"
        "Return JSON with fields:\n"
        "- summary: One-paragraph feedback summary\n"
        "- strengths: List of strong points\n"
        "- areas_to_improve: List of improvement points"
    ),
    input_variables=["question", "answer", "evaluation"],
)


def give_feedback(question, answer, evaluation):
    try:
        final_prompt = prompt.format(
            question=question,
            answer=answer,
            evaluation=evaluation
        )

        response = model.invoke(final_prompt)

        text = response.content.strip()

        try:
            data = json.loads(text)
        except Exception:
            data = {
                "summary": text or "No feedback generated.",
                "strengths": [],
                "areas_to_improve": []
            }

        return data

    except Exception as e:
        print(f"⚠️ Feedback parsing error: {e}")
        return {
            "summary": "No feedback generated.",
            "strengths": [],
            "areas_to_improve": []
        }
