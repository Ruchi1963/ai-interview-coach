from pydantic import BaseModel, Field
from typing import List
import os, re, json
from dotenv import load_dotenv
import google.generativeai as genai
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))


# ---------- SCHEMA ----------
class GapItem(BaseModel):
    skill: str
    jd_importance: str
    resume_coverage: str
    evidence: List[str] = Field(default_factory=list)
    recommended_action: str = ""


class GapReport(BaseModel):
    coverage_score: int
    gaps: List[GapItem] = Field(default_factory=list)
    missing_tools: List[str] = Field(default_factory=list)


gap_parser = PydanticOutputParser(pydantic_object=GapReport)


# ---------- PROMPT LOADING ----------
GAP_PROMPT_TXT_PATH = "prompts/gap_analyze.txt"

if os.path.exists(GAP_PROMPT_TXT_PATH):
    with open(GAP_PROMPT_TXT_PATH, "r", encoding="utf-8") as f:
        GAP_PROMPT_TEXT = f.read()
else:
    GAP_PROMPT_TEXT = (
        "Compare the JD JSON and Resume JSON.\n"
        "Generate the following fields:\n"
        "1. coverage_score\n"
        "2. gaps (array of missing/weak skills)\n"
        "3. missing_tools (array)\n"
        "Return STRICT JSON as per schema."
    )


prompt = PromptTemplate(
    template=(
        "{instructions}\n\n"
        "{format_instructions}\n\n"
        "### JD JSON:\n{jd_json}\n\n"
        "### Resume JSON:\n{resume_json}"
    ),
    input_variables=["jd_json", "resume_json"],
    partial_variables={
        "instructions": GAP_PROMPT_TEXT,
        "format_instructions": gap_parser.get_format_instructions(),
    },
)


# ---------- MODEL ----------
model = ChatGoogleGenerativeAI(
    model="models/gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0.1
)


# ---------- DETERMINISTIC COVERAGE SCORE ----------
def calculate_coverage_score(gaps):
    if not gaps:
        return 100
    total = 0
    for g in gaps:
        cov = g.get("resume_coverage", "").lower()
        if "high" in cov:
            total += 100
        elif "medium" in cov:
            total += 70
        elif "low" in cov:
            total += 40
        else:
            total += 0
    return round(total / len(gaps), 1)


# ---------- MAIN FUNCTION ----------
def analyze_gaps(jd_json: dict, resume_json: dict) -> dict:
    try:
        final_prompt = prompt.format(
            jd_json=json.dumps(jd_json, indent=2),
            resume_json=json.dumps(resume_json, indent=2)
        )

        response = model.invoke(final_prompt)
        raw = response.content.strip()

        # Remove ```json wrappers
        raw = re.sub(r"```json|```", "", raw).strip()

        # Try structured parse
        try:
            parsed = gap_parser.parse(raw)
            output = parsed.dict()
        except:
            # fallback → try json.loads
            try:
                output = json.loads(raw)
            except:
                output = {"gaps": [], "missing_tools": []}

        # Add deterministic score
        output["coverage_score"] = calculate_coverage_score(output.get("gaps", []))
        return output

    except Exception as e:
        print("⚠️ Gap parsing error:", e)
        return {
            "gaps": [],
            "missing_tools": [],
            "coverage_score": 0
        }
