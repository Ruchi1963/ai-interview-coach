from pydantic import BaseModel, Field
from typing import List
import os, json, re
from dotenv import load_dotenv
import google.generativeai as genai
from langchain_core.output_parsers import PydanticOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate

#  Setup 
load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

#  Schema 
class Question(BaseModel):
    skill: str
    difficulty: str
    type: str
    prompt: str
    expected_points: List[str] = Field(default_factory=list)

class QuestionList(BaseModel):
    questions: List[Question]

q_parser = PydanticOutputParser(pydantic_object=QuestionList)

# Prompt Template
prompt_template = PromptTemplate(
    template=(
        "You are a senior interviewer preparing questions for a **{role}** position.\n"
        "The candidate has approximately **{experience}** of experience.\n\n"
        "Here are the parsed details from the job description:\n"
        "Skills: {skills}\n"
        "Tools: {tools}\n"
        "Responsibilities: {responsibilities}\n\n"
        "Below is the skill gap data between the JD and the candidate's resume:\n"
        "{gap_json}\n\n"
        "🧠 Generate **exactly {num_questions} structured interview questions** that:\n"
        "- Are highly relevant to the JD and skill gaps\n"
        "- Include conceptual, scenario-based, and practical questions\n"
        "- Reflect real interviewer tone (not robotic)\n\n"
        "⚙️ Return your response strictly as JSON with this structure:\n"
        "[\n"
        "  {{\n"
        "    'prompt': 'string (the question)',\n"
        "    'skill': 'string (related skill)',\n"
        "    'difficulty': 'easy | medium | hard',\n"
        "    'type': 'conceptual | scenario | practical',\n"
        "    'expected_points': ['key idea 1', 'key idea 2', 'key idea 3']\n"
        "  }}\n"
        "]"
    ),
    input_variables=["role", "experience", "skills", "tools", "responsibilities", "gap_json", "num_questions"],
)

#  Model 
model = ChatGoogleGenerativeAI(
    model="models/gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0.3,
)

# Utility: Clean JSON 
def clean_json_output(raw_text):
    text = str(raw_text).strip()
    text = re.sub(r"^```json", "", text, flags=re.MULTILINE)
    text = re.sub(r"```$", "", text, flags=re.MULTILINE)
    text = re.sub(r"[\n\r]+", " ", text)
    text = re.sub(r",\s*]", "]", text)
    text = re.sub(r",\s*}", "}", text)
    try:
        data = json.loads(text)
        if isinstance(data, dict) and "questions" in data:
            data = data["questions"]
        elif not isinstance(data, list):
            data = [data]
        return data
    except Exception:
        lines = re.findall(r'"prompt"\s*:\s*"([^"]+)"', text)
        return [{"prompt": l, "skill": "General", "difficulty": "Medium", "type": "Conceptual", "expected_points": []} for l in lines]

# Main Function 
def generate_questions(gaps, jd_data=None, role="Data Scientist", experience="2 years", num_questions=5):
    """
    Generate contextual interview questions based on JD and skill gaps.
    """
    try:
        skills = ", ".join(jd_data.get("skills", [])) if jd_data else "General skills"
        tools = ", ".join(jd_data.get("tools", [])) if jd_data else "General tools"
        responsibilities = ", ".join(jd_data.get("responsibilities", [])) if jd_data else "General duties"
        gap_json = json.dumps(gaps, indent=2)

        final_prompt = prompt_template.format(
            role=jd_data.get("role", role) if jd_data else role,
            experience=experience,
            skills=skills,
            tools=tools,
            responsibilities=responsibilities,
            gap_json=gap_json,
            num_questions=num_questions,
        )

        # Direct Gemini call
        response = model.invoke(final_prompt)
        data = clean_json_output(response.content)

        if len(data) > num_questions:
            data = data[:num_questions]

        normalized = []
        for q in data:
            normalized.append({
                "prompt": q.get("prompt", "Describe a recent project you worked on."),
                "skill": q.get("skill", "General").capitalize(),
                "difficulty": q.get("difficulty", "Medium").capitalize(),
                "type": q.get("type", "Conceptual").capitalize(),
                "expected_points": q.get("expected_points", []),
            })
        return normalized

    except Exception as e:
        print("⚠️ Question generation error:", e)
        return [{
            "prompt": "Tell me about a time you had to solve a challenging problem.",
            "skill": "General",
            "difficulty": "Medium",
            "type": "Behavioural",
            "expected_points": []
        }]
