from pydantic import BaseModel, Field
from typing import List
import google.generativeai as genai
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
import os, re, json
from dotenv import load_dotenv

# SETUP
load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# SCHEMA
class JDExtract(BaseModel):
    role: str = Field(description="Official job title or role (e.g., Data Analyst, ML Engineer)")
    department: str = Field(default="", description="Department or domain, if mentioned")
    skills: List[str] = Field(description="List of must-have technical and soft skills")
    tools: List[str] = Field(description="List of tools, frameworks, or libraries mentioned")
    responsibilities: List[str] = Field(description="3–6 bullet points describing key responsibilities")
    experience_level: str = Field(description="Years of experience or seniority mentioned")
    description_summary: str = Field(default="", description="Brief 2–3 line summary of the role")

jd_parser = PydanticOutputParser(pydantic_object=JDExtract)

# PROMPT TEMPLATE
prompt = PromptTemplate(
    template=(
        "You are an expert HR recruiter and AI assistant.\n"
        "Extract structured information from the Job Description below.\n\n"
        "Return ONLY valid JSON following this schema:\n"
        "- role: Job title or designation (e.g., Data Analyst, Product Manager)\n"
        "- department: Department or domain if present (e.g., Marketing, Engineering)\n"
        "- skills: List of required technical and soft skills\n"
        "- tools: List of specific tools, frameworks, or platforms\n"
        "- responsibilities: 3–6 concise key responsibilities\n"
        "- experience_level: Specific range or seniority (e.g., 2–4 years, Mid-level)\n"
        "- description_summary: A short 2–3 line overview of the JD\n\n"
        "{format_instructions}\n\n"
        "### Job Description:\n{jd_text}\n\n"
        "Be precise, consistent, and ensure proper capitalization."
    ),
    input_variables=["jd_text"],
    partial_variables={"format_instructions": jd_parser.get_format_instructions()},
)

# MODEL
model = ChatGoogleGenerativeAI(
    model="models/gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0.1,
)

# MAIN FUNCTION
def parse_jd(jd_text: str) -> dict:
    """Parse JD into structured format with fallback for role, experience, and skills."""
    try:
        # NEW CHAIN → removes LLMChain completely
        chain = prompt | model | jd_parser

        # Execute
        result = chain.invoke({"jd_text": jd_text})
        jd_result = result.dict()

        # FALLBACKS
        if not jd_result.get("role"):
            match = re.search(
                r"(?i)(data\s+\w+|software\s+\w+|machine\s+learning\s+\w+|business\s+\w+|ai\s+\w+|ml\s+\w+|full\s*stack\s+\w+|brand\s+manager|marketing\s+\w+)",
                jd_text,
            )
            jd_result["role"] = match.group(0).strip().title() if match else "General Role"

        if not jd_result.get("experience_level"):
            match = re.search(r"(\d+(\.\d+)?\s*[-–]?\s*\d*\s*(years|yrs)?)", jd_text, re.I)
            jd_result["experience_level"] = match.group(0).strip() if match else "Not specified"

        # If skills missing, fallback keywords
        if not jd_result.get("skills"):
            keywords = re.findall(
                r"\b(Python|SQL|TensorFlow|Pandas|Excel|Communication|Leadership|Creativity|Problem[- ]solving|Data\s+Analysis)\b",
                jd_text, re.I
            )
            jd_result["skills"] = sorted(list(set([k.capitalize() for k in keywords])))

        # Normalize items (capitalize + dedupe)
        for key in ["skills", "tools", "responsibilities"]:
            items = jd_result.get(key, [])
            if isinstance(items, str):
                items = [items]
            cleaned = list({i.strip().capitalize() for i in items if i})
            jd_result[key] = cleaned

        # Default summary
        if not jd_result.get("description_summary"):
            jd_result["description_summary"] = (
                f"This role involves responsibilities related to {', '.join(jd_result.get('skills', [])[:4])} "
                f"and requires {jd_result.get('experience_level', '').lower()} experience."
            )

        return jd_result

    except Exception as e:
        print(f"⚠️ JD Parsing error: {e}")
        return {
            "role": "Unknown Role",
            "department": "",
            "skills": [],
            "tools": [],
            "responsibilities": [],
            "experience_level": "Not specified",
            "description_summary": "",
        }
