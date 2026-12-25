import os

import certifi
import requests
import streamlit as st
from ddgs import DDGS
from ddgs.exceptions import DDGSException
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_openrouter import ChatOpenRouter

# ==============================
# LOAD ENV VARIABLES
# ==============================

os.environ["SSL_CERT_FILE"] = certifi.where()
load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
WEATHERSTACK_API_KEY = os.getenv("WEATHERSTACK_API_KEY")


# ==============================
# TOOLS
# ==============================

@tool
def search_tool(query: str) -> str:
    """Search the web using DuckDuckGo."""
    try:
        results = DDGS().text(query, max_results=5) or []
    except DDGSException as e:
        return f"Search temporarily unavailable: {e}"

    if not results:
        return "No results found."

    return "\n\n".join(
        f"Title: {r.get('title', '')}\n"
        f"Link: {r.get('href', '')}\n"
        f"Description: {r.get('body', '')}"
        for r in results
    )


@tool
def get_weather_data(city: str) -> str:
    """Fetch current weather information for a city."""
    url = "https://api.apilayer.net/weatherstack/current"
    params = {"access_key": WEATHERSTACK_API_KEY, "query": city}

    try:
        data = requests.get(url, params=params, timeout=15).json()
    except (requests.RequestException, ValueError) as e:
        # Only the error type: the full message can contain the API key.
        return f"Weather service unavailable ({type(e).__name__})"

    if "current" not in data:
        return f"Could not fetch weather data for {city}"

    current = data["current"]
    return (
        f"City: {city}\n"
        f"Temperature: {current['temperature']}°C\n"
        f"Weather: {current['weather_descriptions'][0]}\n"
        f"Humidity: {current['humidity']}%"
    )


# ==============================
# AGENT
# ==============================

@st.cache_resource
def build_agent():
    # OpenRouter chooses the model automatically
    llm = ChatOpenRouter(
        model="openrouter/free",
        temperature=0,
        api_key=OPENROUTER_API_KEY,
    )
    return create_agent(
        model=llm,
        tools=[search_tool, get_weather_data],
        system_prompt=(
            "You are a helpful assistant. Use the search tool when you need "
            "current information and use get weather data tool when you need "
            "weather data information."
        ),
    )


# ==============================
# USER INTERFACE
# ==============================

st.set_page_config(page_title="AI Assistant", page_icon="🤖")
st.title("🤖 AI Assistant")
st.caption("Ask me anything. I can search the web and check the weather.")

missing = [
    name
    for name, value in {
        "OPENROUTER_API_KEY": OPENROUTER_API_KEY,
        "WEATHERSTACK_API_KEY": WEATHERSTACK_API_KEY,
    }.items()
    if not value
]
if missing:
    st.error(f"Missing in your .env file: {', '.join(missing)}")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Tools")
    st.markdown("🔎 Web search (DuckDuckGo)\n\n🌤️ Current weather (Weatherstack)")
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.header("Try an example")
    example = None
    for text in [
        "Find the capital of Egypt and then find its current weather.",
        "Give me the latest news on AI",
        "What is the weather in Alexandria?",
    ]:
        if st.button(text, use_container_width=True):
            example = text


def show_steps(steps):
    for step in steps:
        st.markdown(f"**{step['name']}**")
        st.code(step["content"], language=None, wrap_lines=True)


# Show the conversation so far
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message.get("steps"):
            with st.expander("Tools used"):
                show_steps(message["steps"])
        st.markdown(message["content"])

prompt = st.chat_input("Type your question...") or example

if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)

    history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
    ]
    history.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        answer, steps, model_name = "", [], ""
        status = st.status("Thinking...", expanded=True)

        try:
            for update in build_agent().stream(
                {"messages": history}, stream_mode="updates"
            ):
                for node_output in update.values():
                    for msg in (node_output or {}).get("messages", []):
                        if msg.type == "tool":
                            step = {"name": msg.name, "content": str(msg.content)}
                            steps.append(step)
                            with status:
                                show_steps([step])
                        elif msg.type == "ai":
                            for call in msg.tool_calls:
                                status.update(label=f"Running {call['name']}...")
                            if not msg.tool_calls:
                                answer = msg.text
                                model_name = msg.response_metadata.get("model_name", "")
        except Exception as e:
            status.update(label="Something went wrong", state="error")
            st.error(f"The request failed: {e}")
            st.stop()

        status.update(label="Done", state="complete", expanded=False)
        answer = answer or "The model returned an empty answer. Please try again."
        st.markdown(answer)
        if model_name:
            st.caption(f"Model: {model_name}")

    st.session_state.messages.append({"role": "user", "content": prompt})
    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "steps": steps}
    )