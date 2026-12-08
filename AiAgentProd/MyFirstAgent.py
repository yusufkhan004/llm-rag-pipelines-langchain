import os
import certifi
import streamlit as st
from dotenv import load_dotenv
from google import genai

from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_core.messages import HumanMessage, AIMessage
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_community.utilities import OpenWeatherMapAPIWrapper
from langchain_community.tools import OpenWeatherMapQueryRun
from langchain_google_genai import ChatGoogleGenerativeAI

# The modern LangGraph import replacing the deprecated AgentExecutor
from langgraph.prebuilt import create_react_agent

# -----------------------------------------
# 1. Environment & Setup
# -----------------------------------------
os.environ["SSL_CERT_FILE"] = certifi.where()
load_dotenv()

st.set_page_config(page_title="Nexus AI | Multi-Tool Agent", page_icon="✨", layout="wide")

# -----------------------------------------
# 2. Custom CSS for High-End UI
# -----------------------------------------
st.markdown("""
<style>
    .gradient-text {
        font-weight: 800;
        font-size: 3.2rem;
        background: -webkit-linear-gradient(45deg, #00C9FF, #92FE9D);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0px;
    }
    .sub-text {
        font-size: 1.2rem;
        color: #888888;
        margin-top: -10px;
        margin-bottom: 30px;
    }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    [data-testid="stSidebar"] {
        background-color: #0E1117;
        border-right: 1px solid #2B2B36;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------
# 3. Sidebar Configuration & Production Secrets
# -----------------------------------------
with st.sidebar:
    st.markdown("## ⚙️ Control Panel")
    
    with st.expander("🔑 API Credentials", expanded=True):
        # Safe lookup: Catches StreamlitSecretNotFoundError when running locally without secrets.toml
        try:
            env_gemini = st.secrets.get("GEMINI_API_KEY", os.getenv("GEMINI_API_KEY", ""))
            env_tavily = st.secrets.get("TAVILY_API_KEY", os.getenv("TAVILY_API_KEY", ""))
            env_weather = st.secrets.get("OPENWEATHERMAP_API_KEY", os.getenv("OPENWEATHERMAP_API_KEY", ""))
        except Exception:
            env_gemini = os.getenv("GEMINI_API_KEY", "")
            env_tavily = os.getenv("TAVILY_API_KEY", "")
            env_weather = os.getenv("OPENWEATHERMAP_API_KEY", "")

        gemini_key = st.text_input("Gemini API Key", value=env_gemini, type="password")
        tavily_key = st.text_input("Tavily API Key", value=env_tavily, type="password")
        weather_key = st.text_input("OpenWeather Map API Key", value=env_weather, type="password")

    with st.expander("🛠️ Engine Settings", expanded=False):
        max_results = st.slider("Search Depth (Tavily)", min_value=1, max_value=5, value=2)

if not gemini_key or not tavily_key or not weather_key:
    st.info("👋 Welcome! Please ensure all API keys are configured in your deployment secrets or entered below to activate the agent.")
    st.stop()

# Set environment variables for tools that read directly from os.environ
os.environ["GEMINI_API_KEY"] = gemini_key
os.environ["TAVILY_API_KEY"] = tavily_key
os.environ["OPENWEATHERMAP_API_KEY"] = weather_key

# -----------------------------------------
# 4. Agent Initialization (Modern LangGraph)
# -----------------------------------------
@st.cache_resource(show_spinner="Booting AI Core & Discovering Models...")
def initialize_system(gemini_api_key: str, openweather_api_key: str, tavily_results_count: int):
    # A. Dynamically Fetch Model using new Google GenAI SDK
    client = genai.Client(api_key=gemini_api_key)
    valid_models = [
        m.name.replace("models/", "")
        for m in client.models.list()
        if "gemini" in m.name.lower() and not any(ext in m.name.lower() for ext in ["embedding", "imagen", "tts"])
    ]
    active_model = valid_models[0] if valid_models else "gemini-2.0-flash"

    # B. Rate Limiter Configuration
    rate_limiter = InMemoryRateLimiter(requests_per_second=0.066, check_every_n_seconds=0.1, max_bucket_size=4)

    # C. Initialize Tools
    search_tool = TavilySearchResults(max_results=tavily_results_count)
    weather_wrapper = OpenWeatherMapAPIWrapper(openweathermap_api_key=openweather_api_key)
    weather_tool = OpenWeatherMapQueryRun(api_wrapper=weather_wrapper)
    tools = [search_tool, weather_tool]

    # D. Initialize LLM
    llm = ChatGoogleGenerativeAI(
        model=active_model,
        temperature=0,
        google_api_key=gemini_api_key,
        rate_limiter=rate_limiter,
        max_retries=6
    )
    
    # E. Create Modern LangGraph Agent
    system_prompt = "You are a helpful advanced assistant. Use the provided tools to fetch real-time data when necessary to answer the user's questions."
    agent_executor = create_react_agent(llm, tools, state_modifier=system_prompt)
    
    return agent_executor, active_model

# Boot System
agent_executor, active_model_name = initialize_system(gemini_key, weather_key, max_results)

# Render Status Badge in Sidebar
st.sidebar.markdown("---")
st.sidebar.success(f"🟢 **System Online**\n\nRouting via: `{active_model_name}`")

# -----------------------------------------
# 5. Main UI / Hero Section
# -----------------------------------------
col1, col2 = st.columns([0.8, 0.2])
with col1:
    st.markdown('<p class="gradient-text">Nexus AI Assistant</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-text">Autonomous reasoning powered by Google Gemini, LangGraph, Tavily, and OpenWeatherMap.</p>', unsafe_allow_html=True)

st.markdown("---")

# -----------------------------------------
# 6. Chat Interface with LangGraph Streaming
# -----------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "System initialized. I can browse the web in real-time and retrieve global weather data. What shall we investigate today?"}
    ]
    # We also keep a history of LangChain message objects for LangGraph memory
    st.session_state.lc_messages = []

# Render History
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# Handle Input
if user_input := st.chat_input("Ask a question, e.g., 'What is the weather in Tokyo and the latest news there?'"):
    st.session_state.messages.append({"role": "user", "content": user_input})
    st.session_state.lc_messages.append(HumanMessage(content=user_input))
    
    with st.chat_message("user"):
        st.write(user_input)

    with st.chat_message("assistant"):
        # Native Streamlit status container replaces deprecated StreamlitCallbackHandler
        with st.status("🧠 Agent reasoning...", expanded=True) as status:
            final_answer = "No response generated."
            
            try:
                # Stream the LangGraph events
                for chunk in agent_executor.stream({"messages": st.session_state.lc_messages}, stream_mode="updates"):
                    
                    if "agent" in chunk:
                        agent_msg = chunk["agent"]["messages"][-1]
                        
                        # Display Tool Calls natively
                        if hasattr(agent_msg, 'tool_calls') and agent_msg.tool_calls:
                            for tc in agent_msg.tool_calls:
                                st.write(f"🔧 **Tool Call:** `{tc['name']}`")
                                st.write(f"📝 **Args:** `{tc['args']}`")
                        
                        # Capture Final Content
                        if agent_msg.content:
                            final_answer = agent_msg.content
                            
                    elif "tools" in chunk:
                        st.write("✅ **Tool execution complete.**")
                        
                status.update(label="Done!", state="complete", expanded=False)
                st.write(final_answer)
                
                # Save the final answer to session state for both Streamlit UI and LangGraph memory
                st.session_state.messages.append({"role": "assistant", "content": final_answer})
                st.session_state.lc_messages.append(AIMessage(content=final_answer))
                
            except Exception as e:
                status.update(label="Error Occurred", state="error")
                st.error(f"Execution Error: {str(e)}")