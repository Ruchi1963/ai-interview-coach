from pydantic import BaseModel, Field
from typing import List
import google.generativeai as genai
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
import os, json
from dotenv import load_dotenv

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

class Evaluation(BaseModel):
    correctness: int
    depth: int
    clarity: int
    relevance: int
    total_score: int
    missing_points: List[str] = Field(default_factory=list)
    extra_points: List[str] = Field(default_factory=list)

eval_parser = PydanticOutputParser(pydantic_object=Evaluation)

# Load evaluation rubric
EVAL_PROMPT_PATH = "prompts/evaluation_rubric.txt"
EVAL_TEXT = open(EVAL_PROMPT_PATH, "r", encoding="utf-8").read() if os.path.exists(EVAL_PROMPT_PATH) else ""

# Prompt template
prompt = PromptTemplate(
    template=(
        "{instructions}\n\n"
        "{format_instructions}\n\n"
        "### Question:\n{question}\n\n"
        "### Expected Points:\n{expected_points}\n\n"
        "### Candidate Answer:\n{answer}"
    ),
    input_variables=["question", "answer", "expected_points"],
    partial_variables={
        "instructions": EVAL_TEXT,
        "format_instructions": eval_parser.get_format_instructions()
    },
)

# Gemini model
model = ChatGoogleGenerativeAI(
    model="models/gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0.1
)

def evaluate_answer(question: str, answer: str, expected_points: list):
    """
    Evaluate candidate's answer using Gemini + Pydantic parser.
    """
    try:
        # Format prompt using PromptTemplate
        final_prompt = prompt.format(
            question=question,
            answer=answer,
            expected_points=str(expected_points)
        )

        # Direct Gemini call (NO LLMChain)
        raw_output = model.invoke(final_prompt).content

        cleaned = (
            raw_output.replace("```json", "")
                      .replace("```", "")
                      .strip()
        )

        # Try JSON load
        try:
            data = json.loads(cleaned)
            return data

        except Exception:
            # Try Pydantic structured parse
            try:
                parsed = eval_parser.parse(cleaned)
                return parsed.dict()

            except Exception:
                # Final fallback
                return {
                    "correctness": 0,
                    "depth": 0,
                    "clarity": 0,
                    "relevance": 0,
                    "total_score": 0,
                    "missing_points": [],
                    "extra_points": []
                }

    except Exception as e:
        print("⚠️ Evaluation parsing error:", e)
        return {
            "correctness": 0,
            "depth": 0,
            "clarity": 0,
            "relevance": 0,
            "total_score": 0,
            "missing_points": [],
            "extra_points": []
        }
