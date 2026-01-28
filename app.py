import streamlit as st
import pandas as pd
import re
from streamlit.components.v1 import html

# ✅ LangGraph Integration
from graph import run_graph
from agents.evaluator_agent import evaluate_answer
from agents.feedback_agent import give_feedback
from utils.file_loader import load_file_text

# APP CONFIG 
st.set_page_config(page_title="🎤 AI Interview Coach", layout="centered")
st.title("🤖 AI Interview Coach (LangGraph + Adaptive Difficulty)")
st.caption("Upload your Job Description and Resume — experience a conversational AI interview simulation powered by LangGraph with automatic difficulty tuning.")

# STATE INIT
defaults = {
    "chat": [],
    "interview_started": False,
    "setup_done": False,
    "questions": [],
    "index": 0,
    "experience": None,
    "num_questions": None,
    "difficulty": "medium",
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# FILE UPLOAD
st.subheader("📂 Upload Files")
jd_file = st.file_uploader("📄 Upload Job Description", type=["txt", "pdf"])
resume_file = st.file_uploader("📑 Upload Resume", type=["txt", "pdf"])

jd_text = load_file_text(jd_file) if jd_file else ""
resume_text = load_file_text(resume_file) if resume_file else ""

#LANGGRAPH ANALYSIS 
if jd_text and resume_text and not st.session_state.setup_done:
    if st.button("🚀 Analyze & Prepare Interview"):
        with st.spinner("Analyzing JD & Resume via LangGraph..."):
            result = run_graph(jd_text, resume_text)

            jd_data = result.get("jd_data", {})
            resume_data = result.get("resume_data", {})
            gaps = result.get("gap_report", {})
            questions = result.get("questions", [])
            difficulty = result.get("difficulty", "medium")

        st.session_state.update({
            "jd_data": jd_data,
            "resume_data": resume_data,
            "gaps": gaps,
            "questions": questions,
            "difficulty": difficulty,
            "setup_done": True
        })
        st.success(f"✅ JD & Resume analyzed successfully! Difficulty auto-set to **{difficulty.upper()}**.")

        if st.checkbox("🧠 Show Graph Output (Debug Mode)"):
            st.json(result)

#  DISPLAY ANALYSIS RESULTS 
if st.session_state.setup_done and not st.session_state.interview_started:
    jd = st.session_state["jd_data"]
    rs = st.session_state["resume_data"]
    gaps_data = st.session_state["gaps"]
    difficulty = st.session_state["difficulty"]

    #  Difficulty Badge
    difficulty_colors = {"easy": "🟢", "medium": "🟡", "hard": "🔴"}
    st.markdown(
        f"### ⚙️ Adaptive Difficulty: {difficulty_colors.get(difficulty, '🟡')} **{difficulty.upper()}**"
    )

    with st.expander("🧩 Job Description Analysis", expanded=True):
        st.subheader("📘 Must-have Skills")
        st.write(", ".join(jd.get("skills", [])) or "—")
        st.info(f"💼 Experience: {jd.get('experience_level', 'Not specified')}")

    with st.expander("📄 Resume Summary", expanded=True):
        st.subheader("🧠 Skills")
        st.write(", ".join(rs.get("skills", [])) or "—")

    with st.expander("⚖️ Gap Analysis (AI Insight)", expanded=True):
        st.subheader("🧮 Skill Coverage Comparison")
        gaps_list = gaps_data.get("gaps", [])
        coverage_score = gaps_data.get("coverage_score", None)

        if gaps_list:
            df = pd.DataFrame(gaps_list)
            df = df[["skill", "jd_importance", "resume_coverage", "recommended_action"]]
            df.columns = ["Skill", "JD Importance", "Resume Coverage", "Recommended Action"]

            def coverage_to_percent(c):
                if isinstance(c, str):
                    c = c.lower()
                    if "high" in c:
                        return 100
                    elif "medium" in c:
                        return 70
                    elif "low" in c:
                        return 40
                return 0

            df["Coverage %"] = df["Resume Coverage"].apply(coverage_to_percent)

            if coverage_score:
                st.progress(coverage_score / 100)
                st.write(f"**Overall Coverage Score:** {coverage_score}%")

            st.dataframe(df[["Skill", "JD Importance", "Resume Coverage", "Coverage %", "Recommended Action"]],
                         use_container_width=True)
        else:
            st.info("✅ Resume covers all key skills! No major gaps detected.")

    if st.button("🎯 Start Chat Interview"):
        st.session_state.interview_started = True

        role = jd.get("role", "Data Scientist")
        exp_message = f"This interview will be conducted at a **{difficulty.upper()}** level for the **{role}** position."
        st.session_state.chat = [
            {"role": "ai", "content": f"👋 Hi there! I'm your AI interviewer. {exp_message}"},
            {"role": "ai", "content": "How many questions would you like in this interview? (3–10)"}
        ]
        st.rerun()

#  CHAT MODE 
if st.session_state.interview_started:
    st.markdown("---")
    st.header("🎤 Live Interview Chat")

    # Chat UI
    chat_html = """
    <style>
    .chat-box {max-height: 500px; overflow-y: auto; padding: 10px;}
    .ai-bubble {
        background: #2b2d31; color: #e3e6ea;
        padding: 12px 15px; border-radius: 10px;
        margin: 8px 0; border-left: 4px solid #00b4d8;
    }
    .user-bubble {
        background: #0078ff33; color: #ffffff;
        padding: 12px 15px; border-radius: 10px;
        margin: 8px 0; text-align: right;
        border-right: 4px solid #0078ff;
    }
    </style>
    <div class='chat-box'>
    """

    for msg in st.session_state.chat:
        if msg["role"] == "ai":
            chat_html += f"<div class='ai-bubble'>🤖 <b>AI:</b> {msg['content']}</div>"
        else:
            chat_html += f"<div class='user-bubble'>🧑‍💼 <b>You:</b> {msg['content']}</div>"
    chat_html += "</div>"
    html(chat_html, height=550)

    # Number of questions stage
    if not st.session_state.num_questions:
        user_input = st.chat_input("Enter number of questions (3–10):")
        if user_input:
            try:
                num_q = int(user_input)
                if 3 <= num_q <= 10:
                    st.session_state.chat.append({"role": "user", "content": str(num_q)})
                    st.session_state.num_questions = num_q
                    qs = st.session_state["questions"][:num_q]
                    st.session_state.questions = qs
                    st.session_state.index = 0
                    first_q = qs[0]["prompt"]
                    st.session_state.chat.append({
                        "role": "ai",
                        "content": f"Perfect! Let’s begin your interview.\n\nQuestion 1️⃣: {first_q}"
                    })
                    st.rerun()
                else:
                    st.session_state.chat.append({"role": "ai", "content": "Please enter a number between 3 and 10."})
            except ValueError:
                st.session_state.chat.append({"role": "ai", "content": "Please enter a valid number."})
            st.rerun()

    # Question-answer stage
    elif st.session_state.index < len(st.session_state.questions):
        total_q = len(st.session_state.questions)
        st.progress((st.session_state.index + 1) / total_q)
        q = st.session_state.questions[st.session_state.index]
        st.markdown(f"**Question {st.session_state.index + 1} of {total_q}**")

        user_input = st.chat_input(f"Your answer to Question {st.session_state.index + 1}:")
        if user_input:
            st.session_state.chat.append({"role": "user", "content": user_input})
            with st.spinner("Evaluating your answer..."):
                eval_result = evaluate_answer(q["prompt"], user_input, q.get("expected_points", []))
                feedback = give_feedback(q["prompt"], user_input, eval_result)

            # Feedback parsing
            score = eval_result.get('total_score', 0)
            raw_summary = feedback.get('summary', '')
            summary = re.sub(r"```json|```|[{]|[}]|\"summary\":", "", raw_summary).strip()

            strengths = feedback.get('strengths', [])
            areas = feedback.get('areas_to_improve', [])

            # Backup extraction if JSON got mixed into text
            if (not strengths or not areas) and isinstance(raw_summary, str):
                extracted_strengths = re.findall(r'"strengths":\s*\[(.*?)\]', raw_summary, re.DOTALL)
                extracted_areas = re.findall(r'"areas_to_improve":\s*\[(.*?)\]', raw_summary, re.DOTALL)
                if extracted_strengths:
                    strengths = [s.strip().strip('"').strip() for s in extracted_strengths[0].split(",") if s.strip()]
                if extracted_areas:
                    areas = [a.strip().strip('"').strip() for a in extracted_areas[0].split(",") if a.strip()]

            strengths_text = "<br>".join([f"- {s}" for s in strengths]) if strengths else "—"
            areas_text = "<br>".join([f"- {a}" for a in areas]) if areas else "—"

            # Clean summary text
            summary_clean = re.sub(r'("strengths":.*|\[.*?\]|\{.*?\})', '', summary, flags=re.DOTALL).strip()

            reply = f"""
⭐ **Score:** {score}/10  
🧠 **Feedback Summary:**  
{summary_clean}<br><br>

**💪 Strengths:**<br>
{strengths_text}<br><br>

**🧩 Areas to Improve:**<br>
{areas_text}
"""

            st.session_state.chat.append({"role": "ai", "content": reply})

            st.session_state.index += 1
            if st.session_state.index < len(st.session_state.questions):
                next_q = st.session_state.questions[st.session_state.index]["prompt"]
                st.session_state.chat.append({
                    "role": "ai",
                    "content": f"Next question ({st.session_state.index + 1}️⃣): {next_q}"
                })
            else:
                st.session_state.chat.append({
                    "role": "ai",
                    "content": "🎉 That concludes your interview! Great job 👏"
                })
            st.rerun()

    # End of interview
    else:
        st.success("🎉 Interview complete! Well done 👏")
        if st.button("🔁 Restart Interview"):
            for key in ["chat", "questions", "index", "interview_started", "experience", "num_questions", "difficulty"]:
                st.session_state.pop(key, None)
            st.toast("Interview restarted successfully!", icon="🔄")
            st.rerun()
