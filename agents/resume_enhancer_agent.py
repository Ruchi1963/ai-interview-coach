from pydantic import BaseModel, Field
from typing import List
import os
from dotenv import load_dotenv
import google.generativeai as genai
from langchain_core.output_parsers import PydanticOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate

from langchain.chains import LLMChain

# =========================
# 🔑 Load API Key
# =========================
load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# =========================
# 🧱 Schema for Structured Output
# =========================
class ResumeEnhancement(BaseModel):
    summary: str = Field(description="Short summary of overall resume impression")
    improvements: List[str] = Field(description="Actionable improvement suggestions for resume content")
    missing_skills: List[str] = Field(description="Important skills missing from resume based on JD")
    formatting_tips: List[str] = Field(description="Resume layout or formatting recommendations")

resume_enhancer_parser = PydanticOutputParser(pydantic_object=ResumeEnhancement)


PROMPT_PATH = "prompts/resume_enhancer.txt"

if os.path.exists(PROMPT_PATH):
    with open(PROMPT_PATH, "r", encoding="utf-8") as f:
        ENHANCER_PROMPT = f.read()
else:
    ENHANCER_PROMPT = """
    You are a career coach. Analyze JD, resume, and feedback.
    Suggest improvements, missing skills, and formatting tips in JSON.
    """



model = ChatGoogleGenerativeAI(
    model="models/gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0.1
)



prompt = PromptTemplate(
    template=(
        "{instructions}\n\n"
        "{format_instructions}\n\n"
        "### Job Description JSON:\n{jd_json}\n\n"
        "### Resume JSON:\n{resume_json}\n\n"
        "### Interview Feedback JSON:\n{feedback_json}"
    ),
    input_variables=["jd_json", "resume_json", "feedback_json"],
    partial_variables={
        "instructions": ENHANCER_PROMPT,
        "format_instructions": resume_enhancer_parser.get_format_instructions()
    },
)


def enhance_resume(jd_json: dict, resume_json: dict, feedback_json: dict) -> dict:
    """
    Generate actionable improvement suggestions for a resume
    based on the job description and interview feedback.
    """
    try:
        chain = LLMChain(llm=model, prompt=prompt, output_parser=resume_enhancer_parser)
        result = chain.run(
            jd_json=str(jd_json),
            resume_json=str(resume_json),
            feedback_json=str(feedback_json)
        )
        parsed = resume_enhancer_parser.parse(result)
        return parsed.dict()
    except Exception as e:
        print("⚠️ Resume Enhancement Parsing Error:", e)
        return {
            "summary": "",
            "improvements": [],
            "missing_skills": [],
            "formatting_tips": []
        }
