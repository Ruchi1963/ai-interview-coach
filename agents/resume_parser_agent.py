from pydantic import BaseModel, Field
from typing import List
import google.generativeai as genai
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
import os, json, re
from dotenv import load_dotenv

# Load API key
load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# ---------------- SCHEMA ----------------
class ResumeExtract(BaseModel):
    skills: List[str] = Field(default_factory=list)
    projects: List[str] = Field(default_factory=list)
    achievements: List[str] = Field(default_factory=list)

resume_parser = PydanticOutputParser(pydantic_object=ResumeExtract)

# ---------------- PROMPT ----------------
prompt = PromptTemplate(
    template=(
        "You are an expert resume analyst.\n\n"
        "Extract the following information ONLY in valid JSON:\n"
        "- skills: list of technical or relevant skills\n"
        "- projects: list of major project titles\n"
        "- achievements: list of quantifiable accomplishments\n\n"
        "{format_instructions}\n\n"
        "### Resume:\n{resume_text}"
    ),
    input_variables=["resume_text"],
    partial_variables={"format_instructions": resume_parser.get_format_instructions()},
)

# ---------------- MODEL ----------------
model = ChatGoogleGenerativeAI(
    model="models/gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0.1,
)

# ---------------- PARSE FUNCTION ----------------
def parse_resume(resume_text: str) -> dict:
    try:
        # Build final prompt
        final_prompt = prompt.format(resume_text=resume_text)

        # Call Gemini
        response = model.invoke(final_prompt)
        raw = response.content.strip()

        # Clean JSON artifacts
        raw = re.sub(r"```json|```", "", raw).strip()

        # Parse JSON safely
        try:
            parsed = resume_parser.parse(raw)
            return parsed.dict()
        except Exception:
            # fallback JSON extraction
            data = {}
            try:
                data = json.loads(raw)
            except:
                pass

            return {
                "skills": data.get("skills", []),
                "projects": data.get("projects", []),
                "achievements": data.get("achievements", []),
            }

    except Exception as e:
        print("⚠️ Resume parsing error:", e)
        return {"skills": [], "projects": [], "achievements": []}
