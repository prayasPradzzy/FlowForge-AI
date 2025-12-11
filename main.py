import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
import operator
import os

# Page config
st.set_page_config(page_title="FlowForge AI — Research, Content & Code Reviewer", page_icon="🤖", layout="wide")

# Title and description
st.title("🤖 FlowForge AI — Research, Content & Code Reviewer")
st.markdown("*Powered by LangChain, LangGraph, and Google Gemini*")

# Sidebar for API key and settings
with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input("Enter Gemini API Key", type="password", key="api_key")
    
    if api_key:
        os.environ["GOOGLE_API_KEY"] = api_key
        st.success("✅ API Key configured!")
    else:
        st.warning("⚠️ Please enter your Gemini API key to continue")
    
    st.divider()
    st.markdown("""
    ### About this App
    This application demonstrates:
    - **Multi-Agent Workflows** with LangGraph
    - **Research Assistant** workflow
    - **Content Creator** workflow
    - **Code Reviewer** workflow
    """)

# Define state for the graph
class GraphState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]
    current_step: str
    final_output: str

# Initialize LLM
@st.cache_resource
def get_llm(api_key):
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=api_key,
        temperature=0.7
    )

# Research Assistant Workflow
def create_research_workflow(llm):
    def researcher_node(state: GraphState):
        messages = state["messages"]
        last_message = messages[-1].content
        
        prompt = f"""You are a research assistant. Analyze this query and provide key research points:
        Query: {last_message}
        
        Provide 3-4 main research points to investigate."""
        
        response = llm.invoke([HumanMessage(content=prompt)])
        return {
            "messages": [AIMessage(content=response.content)],
            "current_step": "research"
        }
    
    def analyzer_node(state: GraphState):
        research_points = state["messages"][-1].content
        
        prompt = f"""Based on these research points, provide detailed analysis:
        {research_points}
        
        Give comprehensive insights for each point."""
        
        response = llm.invoke([HumanMessage(content=prompt)])
        return {
            "messages": [AIMessage(content=response.content)],
            "current_step": "analysis"
        }
    
    def summarizer_node(state: GraphState):
        analysis = state["messages"][-1].content
        
        prompt = f"""Create a concise executive summary of this analysis:
        {analysis}
        
        Provide a clear, actionable summary."""
        
        response = llm.invoke([HumanMessage(content=prompt)])
        return {
            "messages": [AIMessage(content=response.content)],
            "current_step": "summary",
            "final_output": response.content
        }
    
    workflow = StateGraph(GraphState)
    workflow.add_node("researcher", researcher_node)
    workflow.add_node("analyzer", analyzer_node)
    workflow.add_node("summarizer", summarizer_node)
    
    workflow.set_entry_point("researcher")
    workflow.add_edge("researcher", "analyzer")
    workflow.add_edge("analyzer", "summarizer")
    workflow.add_edge("summarizer", END)
    
    return workflow.compile()

# Content Creator Workflow
def create_content_workflow(llm):
    def ideation_node(state: GraphState):
        topic = state["messages"][-1].content
        
        prompt = f"""Generate 3 creative content ideas for this topic:
        Topic: {topic}
        
        Provide unique angles and hooks for each idea."""
        
        response = llm.invoke([HumanMessage(content=prompt)])
        return {
            "messages": [AIMessage(content=response.content)],
            "current_step": "ideation"
        }
    
    def writer_node(state: GraphState):
        ideas = state["messages"][-1].content
        
        prompt = f"""Based on these ideas, write engaging content:
        {ideas}
        
        Choose the best idea and create a complete, engaging piece."""
        
        response = llm.invoke([HumanMessage(content=prompt)])
        return {
            "messages": [AIMessage(content=response.content)],
            "current_step": "writing"
        }
    
    def editor_node(state: GraphState):
        content = state["messages"][-1].content
        
        prompt = f"""Review and improve this content:
        {content}
        
        Provide the polished final version with improvements."""
        
        response = llm.invoke([HumanMessage(content=prompt)])
        return {
            "messages": [AIMessage(content=response.content)],
            "current_step": "editing",
            "final_output": response.content
        }
    
    workflow = StateGraph(GraphState)
    workflow.add_node("ideation", ideation_node)
    workflow.add_node("writer", writer_node)
    workflow.add_node("editor", editor_node)
    
    workflow.set_entry_point("ideation")
    workflow.add_edge("ideation", "writer")
    workflow.add_edge("writer", "editor")
    workflow.add_edge("editor", END)
    
    return workflow.compile()

# Code Reviewer Workflow
def create_code_review_workflow(llm):
    def analyzer_node(state: GraphState):
        code = state["messages"][-1].content
        
        prompt = f"""Analyze this code for issues:
        {code}
        
        Identify bugs, security issues, and performance problems."""
        
        response = llm.invoke([HumanMessage(content=prompt)])
        return {
            "messages": [AIMessage(content=response.content)],
            "current_step": "analysis"
        }
    
    def suggester_node(state: GraphState):
        analysis = state["messages"][-1].content
        
        prompt = f"""Based on this analysis, suggest improvements:
        {analysis}
        
        Provide specific code improvements and best practices."""
        
        response = llm.invoke([HumanMessage(content=prompt)])
        return {
            "messages": [AIMessage(content=response.content)],
            "current_step": "suggestions",
            "final_output": response.content
        }
    
    workflow = StateGraph(GraphState)
    workflow.add_node("analyzer", analyzer_node)
    workflow.add_node("suggester", suggester_node)
    
    workflow.set_entry_point("analyzer")
    workflow.add_edge("analyzer", "suggester")
    workflow.add_edge("suggester", END)
    
    return workflow.compile()

# Main app interface
if api_key:
    llm = get_llm(api_key)
    
    tab1, tab2, tab3 = st.tabs(["🔍 Research Assistant", "✍️ Content Creator", "💻 Code Reviewer"])
    
    with tab1:
        st.header("Research Assistant Workflow")
        st.markdown("Multi-agent research workflow: Researcher → Analyzer → Summarizer")
        
        research_query = st.text_area(
            "Enter your research query:",
            placeholder="e.g., What are the latest trends in quantum computing?",
            height=100
        )
        
        if st.button("🚀 Start Research", key="research_btn"):
            if research_query:
                with st.spinner("Running research workflow..."):
                    workflow = create_research_workflow(llm)
                    
                    initial_state = {
                        "messages": [HumanMessage(content=research_query)],
                        "current_step": "start",
                        "final_output": ""
                    }
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.subheader("📊 Research Phase")
                    with col2:
                        st.subheader("🔬 Analysis Phase")
                    with col3:
                        st.subheader("📝 Summary Phase")
                    
                    result = workflow.invoke(initial_state)
                    
                    with col1:
                        st.info(result["messages"][1].content)
                    with col2:
                        st.info(result["messages"][2].content)
                    with col3:
                        st.success(result["final_output"])
            else:
                st.warning("Please enter a research query")
    
    with tab2:
        st.header("Content Creator Workflow")
        st.markdown("Multi-agent content creation: Ideation → Writer → Editor")
        
        content_topic = st.text_input(
            "Enter your content topic:",
            placeholder="e.g., The future of sustainable energy"
        )
        
        if st.button("✨ Create Content", key="content_btn"):
            if content_topic:
                with st.spinner("Creating content..."):
                    workflow = create_content_workflow(llm)
                    
                    initial_state = {
                        "messages": [HumanMessage(content=content_topic)],
                        "current_step": "start",
                        "final_output": ""
                    }
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.subheader("💡 Ideation")
                    with col2:
                        st.subheader("✍️ Writing")
                    with col3:
                        st.subheader("✅ Editing")
                    
                    result = workflow.invoke(initial_state)
                    
                    with col1:
                        st.info(result["messages"][1].content)
                    with col2:
                        st.info(result["messages"][2].content)
                    with col3:
                        st.success(result["final_output"])
            else:
                st.warning("Please enter a content topic")
    
    with tab3:
        st.header("Code Reviewer Workflow")
        st.markdown("Multi-agent code review: Analyzer → Suggester")
        
        code_input = st.text_area(
            "Paste your code here:",
            placeholder="def example():\n    # Your code here\n    pass",
            height=200
        )
        
        if st.button("🔍 Review Code", key="code_btn"):
            if code_input:
                with st.spinner("Reviewing code..."):
                    workflow = create_code_review_workflow(llm)
                    
                    initial_state = {
                        "messages": [HumanMessage(content=code_input)],
                        "current_step": "start",
                        "final_output": ""
                    }
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.subheader("🔍 Analysis")
                    with col2:
                        st.subheader("💡 Suggestions")
                    
                    result = workflow.invoke(initial_state)
                    
                    with col1:
                        st.info(result["messages"][1].content)
                    with col2:
                        st.success(result["final_output"])
            else:
                st.warning("Please paste some code to review")
else:
    st.info("👈 Please enter your Gemini API key in the sidebar to get started")
    
    with st.expander("📚 How to get a Gemini API Key"):
        st.markdown("""
        1. Visit [Google AI Studio](https://makersuite.google.com/app/apikey)
        2. Sign in with your Google account
        3. Click "Create API Key"
        4. Copy the key and paste it in the sidebar
        """)

# Footer
st.divider()
st.markdown("""
<div style='text-align: center'>
    <p>Built with LangChain, LangGraph, and Google Gemini | 
    <a href='https://python.langchain.com/docs/langgraph'>LangGraph Docs</a></p>
</div>
""", unsafe_allow_html=True)