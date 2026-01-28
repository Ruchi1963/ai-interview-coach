from agents.jd_parser_agent import parse_jd
from agents.resume_parser_agent import parse_resume
from agents.gap_analyzer_agent import analyze_gaps
from agents.question_gen_agent import generate_questions
from agents.evaluator_agent import evaluate_answer
from agents.feedback_agent import give_feedback

# ---- 1️⃣ Dummy Job Description ----
jd_text = """
Job Title: Data Analyst
Experience Required: 2-4 years
Skills: SQL, Python, Data Visualization, Dashboarding
Responsibilities:
- Analyze data to generate business insights
- Build dashboards and reports
"""

# ---- 2️⃣ Dummy Resume ----
resume_text = """
Name: Prateek Verma
Experience: 2 years
Skills: Python, Pandas, SQL, Excel
Projects:
- Built interactive dashboards using Power BI
- Automated sales data cleaning with Python
"""

print("🔹 Checking JD Parser...")
jd_data = parse_jd(jd_text)
print("JD OUTPUT:", jd_data, "\n")

print("🔹 Checking Resume Parser...")
resume_data = parse_resume(resume_text)
print("RESUME OUTPUT:", resume_data, "\n")

print("🔹 Checking Gap Analyzer...")
gaps = analyze_gaps(jd_data, resume_data)
print("GAPS OUTPUT:", gaps, "\n")

print("🔹 Checking Question Generator...")
questions = generate_questions(gaps, role=jd_data.get("role", "Data Analyst"), experience=jd_data.get("experience_level", ""), num_questions=3)
print("QUESTIONS OUTPUT:", questions, "\n")

print("🔹 Checking Evaluator + Feedback...")
if questions:
    q = questions[0]
    answer = "I would use Python and SQL for ETL, then build dashboards in Power BI."
    eval_result = evaluate_answer(q["prompt"], answer, q.get("expected_points", []))
    print("EVALUATE OUTPUT:", eval_result, "\n")

    feedback = give_feedback(q["prompt"], answer, eval_result)
    print("FEEDBACK OUTPUT:", feedback, "\n")

print("✅ Done testing all agents!")
