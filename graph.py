from langgraph.graph import StateGraph, END

# Import all your agent modules
from agents.jd_parser_agent import parse_jd
from agents.resume_parser_agent import parse_resume
from agents.gap_analyzer_agent import analyze_gaps
from agents.question_gen_agent import generate_questions
from agents.evaluator_agent import evaluate_answer
from agents.feedback_agent import give_feedback
import re


def initial_state():
    return {
        "jd_text": "",
        "resume_text": "",
        "role": "Data Scientist",
        "jd_data": None,
        "resume_data": None,
        "gap_report": None,
        "difficulty": "medium",
        "questions": [],
        "current_question": None,
        "user_answer": None,
        "evaluation": None,
        "feedback": None
    }


# NODES 
def node_parse_jd(state):
    """Extract key skills & experience from JD."""
    jd_data = parse_jd(state["jd_text"])
    state["jd_data"] = jd_data
    state["role"] = jd_data.get("role", state.get("role", "Data Scientist"))
    print(f"✅ JD Parsed Successfully — Role: {state['role']}")
    return state


def node_parse_resume(state):
    """Extract skills & experience from Resume."""
    resume_data = parse_resume(state["resume_text"])
    state["resume_data"] = resume_data
    print("✅ Resume Parsed Successfully.")
    return state


def node_gap_analysis(state):
    """Compare JD and Resume to find missing skills."""
    gaps = analyze_gaps(state["jd_data"], state["resume_data"])
    state["gap_report"] = gaps
    print("🧩 Gap Analysis Complete.")
    return state


def node_difficulty_tuner(state):
    """Automatically determine interview difficulty based on JD experience level."""
    jd_data = state.get("jd_data", {})
    exp_text = jd_data.get("experience_level", "").lower()

    difficulty = "medium"
    if re.search(r"(intern|entry|fresher|junior)", exp_text):
        difficulty = "easy"
    elif re.search(r"(mid|associate|intermediate)", exp_text):
        difficulty = "medium"
    elif re.search(r"(senior|lead|manager|expert)", exp_text):
        difficulty = "hard"
    elif re.search(r"(\d+(\.\d+)?\s*-\s*\d+)", exp_text):
        # numeric ranges
        years = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", exp_text)]

        avg = sum(years) / len(years) if years else 3
        if avg <= 2:
            difficulty = "easy"
        elif avg <= 5:
            difficulty = "medium"
        else:
            difficulty = "hard"

    state["difficulty"] = difficulty
    print(f"⚙️ Difficulty tuned automatically to: {difficulty.upper()}")
    return state


def node_generate_questions(state):
    """
    Generate contextual interview questions using JD, Resume, and Gap data.
    Difficulty level affects complexity and tone of questions.
    """
    jd_data = state.get("jd_data", {})
    gaps = state.get("gap_report", {})
    role = jd_data.get("role", state.get("role", "Data Scientist"))
    experience = jd_data.get("experience_level", "2 years")
    difficulty = state.get("difficulty", "medium")

    questions = generate_questions(
        gaps=gaps,
        jd_data=jd_data,
        role=role,
        experience=f"{experience} ({difficulty} difficulty)",
        num_questions=5
    )

    state["questions"] = questions or []
    if questions:
        state["current_question"] = questions[0]
        print(f"❓ Generated {len(questions)} {difficulty}-level questions for role: {role}")
    else:
        print("⚠️ No questions generated — check JD or gaps input.")
    return state


def node_evaluate_answer(state):
    """Evaluate candidate answer."""
    if not state.get("current_question"):
        print("⚠️ No current question to evaluate.")
        return state

    q = state["current_question"]
    ans = state.get("user_answer", "")

    eval_result = evaluate_answer(q["prompt"], ans, q.get("expected_points", []))
    state["evaluation"] = eval_result
    print("💯 Evaluation Complete.")
    return state


def node_feedback(state):
    """Generate AI feedback based on evaluation."""
    if not state.get("current_question"):
        print("⚠️ No question context for feedback.")
        return state

    q = state["current_question"]
    fb = give_feedback(q["prompt"], state.get("user_answer", ""), state.get("evaluation", {}))
    state["feedback"] = fb
    print("🧠 Feedback Generated.")
    return state


# WORKFLOW -
workflow = StateGraph(dict)

# Define graph nodes
workflow.add_node("parse_jd", node_parse_jd)
workflow.add_node("parse_resume", node_parse_resume)
workflow.add_node("gap_analysis", node_gap_analysis)
workflow.add_node("difficulty_tuner", node_difficulty_tuner)
workflow.add_node("question_gen", node_generate_questions)
workflow.add_node("evaluation", node_evaluate_answer)
workflow.add_node("feedback", node_feedback)

# Define execution flow
workflow.set_entry_point("parse_jd")
workflow.add_edge("parse_jd", "parse_resume")
workflow.add_edge("parse_resume", "gap_analysis")
workflow.add_edge("gap_analysis", "difficulty_tuner")
workflow.add_edge("difficulty_tuner", "question_gen")
workflow.add_edge("question_gen", END)

workflow.add_edge("evaluation", "feedback")
workflow.add_edge("feedback", END)

# Compile the graph
graph = workflow.compile()


# RUN FUNCTION 
def run_graph(jd_text: str, resume_text: str, role: str = "Data Scientist"):
    """
    Executes LangGraph pipeline:
      JD -> Resume -> Gap Analysis -> Difficulty Tuning -> Question Generation
    """
    state = initial_state()
    state["jd_text"] = jd_text
    state["resume_text"] = resume_text
    state["role"] = role

    result = graph.invoke(state)
    return result


#  DEMO 
if __name__ == "__main__":
    print("🚀 Running AI Interview Coach Graph...\n")

    jd_text = """We are looking for a Senior Data Scientist with 5+ years of experience
    in machine learning, Python, TensorFlow, and cloud-based deployment (AWS/GCP)."""
    
    resume_text = """Data Scientist with 2 years of experience in ML model development and TensorFlow,
    experienced with Python and data preprocessing."""

    result = run_graph(jd_text, resume_text)

    print("\n✅ Pipeline Complete!")
    print(f"🧩 Difficulty: {result.get('difficulty', '').capitalize()}")
    print(f"🎯 Role: {result['jd_data'].get('role', '')}")
    print(f"📘 JD Skills: {result['jd_data'].get('skills', [])}")
    print(f"📄 Resume Skills: {result['resume_data'].get('skills', [])}")
    print(f"❓ Generated Questions: {len(result.get('questions', []))}")
