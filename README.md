🎤 AI Interview Coach (Gemini 2.5 Flash)
🧠 Smart AI-Powered Interview Simulator — JD & Resume Analysis | Gap Detection | Adaptive Q&A | Real-Time Evaluation🚀 Overview

AI Interview Coach is an intelligent, end-to-end mock interview system that helps candidates prepare for real-world interviews by:

Analyzing uploaded Job Descriptions (JD) and Resumes

Performing AI-driven Gap Analysis

Generating personalized interview questions based on missing skills

Evaluating user answers using Gemini 2.5 Flash

Providing human-like feedback (score, strengths, areas of improvement)

All this — in a conversational chat interface, built with Streamlit and powered by Google Gemini + LangChain agents.🧩 Features
Feature Description
📄 JD Parser Agent Extracts key skills, tools, and experience level from a job description
🧠 Resume Parser Agent Detects skills, projects, and achievements from user’s resume
⚖️ Gap Analyzer Agent Compares JD and resume to find missing or underrepresented skills
❓ Question Generator Agent Creates tailored interview questions based on detected gaps
🎯 Evaluator Agent Scores candidate answers on clarity, depth, and relevance
💬 Feedback Agent Provides structured, human-like feedback — strengths & areas to improve
💻 Streamlit Chat UI Realistic chat-based interview interface with typing animations
🔍 Smart Experience Detection Automatically adjusts difficulty level based on JD experience range

###how to start this####
Create a Virtual Environment
python -m venv .venv
source .venv/bin/activate # On macOS/Linux
.venv\Scripts\activate # On Windows

3️⃣ Install Dependencies
pip install -r requirements.txt

4️⃣ Add Google API Key

Create a .env file in the project root:

GOOGLE_API_KEY=your_google_generative_ai_key_here

5️⃣ Run the App
python -m streamlit run app.py


