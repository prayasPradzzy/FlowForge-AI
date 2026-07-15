🌟 FlowForge AI — Research, Content & Code Reviewer
Research Assistant • Content Creator • Code Reviewer

Powered by LangGraph, LangChain, and Google Gemini 2.5 Flash

📌 Overview

FlowForge AI is a multi-agent AI workflow application built using LangGraph and Google Gemini.
It demonstrates how to design structured, multi-step reasoning pipelines for three real-world tasks:

🔍 Research Assistant Workflow
(Researcher → Analyzer → Summarizer)

✍️ Content Creator Workflow
(Ideation → Writer → Editor)

💻 Code Reviewer Workflow
(Analyzer → Suggester)

The UI is implemented in Streamlit, providing an interactive and easy-to-use interface to test each workflow.

🚀 Features
✔ Multi-step LangGraph pipelines

Each workflow follows a clear ordered graph of AI nodes.

✔ Gemini 2.5 Flash integration

Fast, cheap, and powerful LLM for real-time responses.

✔ Structured output & staged processing

Each stage produces visible output in real-time.

✔ Clean, tabbed Streamlit UI

Includes:

Research tab

Content creation tab

Code review tab

API key configuration sidebar

✔ Lightweight & modular design

Easy to modify and extend for new workflows or agents.

🧠 How It Works
1. StateGraph & GraphState

LangGraph manages a shared state across nodes:

class GraphState(TypedDict):
    messages: Sequence[BaseMessage]
    current_step: str
    final_output: str


The pipeline works like a small directed graph where each node:

Reads state

Produces new messages

Sends updated state to the next node

2. Workflow Examples
🔍 Research Assistant
User Query
   ↓
Researcher Node → Generates research points  
   ↓
Analyzer Node → Deep analysis  
   ↓
Summarizer Node → Executive summary

✍️ Content Creator
Topic → Ideation Node → Writing Node → Editing Node

💻 Code Reviewer
Code → Analyzer Node → Suggester Node

💻 Tech Stack
Component	Purpose
Streamlit	UI / Frontend
LangChain	LLM Messaging + Tooling
LangGraph	Workflow orchestration
Google Gemini 2.5 Flash	LLM backend
Python	Core logic
📦 Installation
1️⃣ Clone the repository
git clone <your-repo-url>
cd <project-folder>

2️⃣ Install dependencies
pip install -r requirements.txt

3️⃣ Add your Gemini API key

In the app sidebar, paste your key, or set environment variable:

export GOOGLE_API_KEY="your_api_key"

4️⃣ Run the app
streamlit run app.py

🖥️ Using the App

Once the app launches, you can:

🔹 1. Enter your Gemini API key

Required for all workflows.

🔹 2. Pick a workflow tab

Research Assistant

Content Creator

Code Reviewer

🔹 3. Provide input

The graph runs automatically and displays each stage’s generated output.

🔹 4. View the final output

Summaries, content drafts, or code suggestions based on your input.

📂 Project Structure
app.py                    # Main Streamlit application
README.md                 # Documentation
requirements.txt          # Dependencies

🧩 Future Improvements

Here are some natural next steps:

Add Groq / OpenAI model switching

Add web search tools for deeper research workflows

Add memory-enabled workflows

Add user accounts with saved results

Build dynamic LangGraph routing based on task detection

📜 License

MIT License — free to use, modify, and build upon.

🙌 Author

Created by Pradzzy

If you found this helpful, ⭐ star the repo and connect on LinkedIn!

