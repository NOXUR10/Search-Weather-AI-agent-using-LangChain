import os
import certifi
from dotenv import load_dotenv

from langchain_openrouter import ChatOpenRouter
from ddgs import DDGS
from ddgs.exceptions import DDGSException
from langchain.tools import tool
from langsmith import Client
import requests
from langchain.agents import create_agent

# ==============================
# LOAD ENV VARIABLES
# ==============================

os.environ["SSL_CERT_FILE"] = certifi.where()

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
WEATHERSTACK_API_KEY = os.getenv("WEATHERSTACK_API_KEY")

if not OPENROUTER_API_KEY:
    raise ValueError("OPENROUTER_API_KEY not found in .env file")
if not WEATHERSTACK_API_KEY:
    raise ValueError("WEATHERSTACK_API_KEY not found in .env file")

print("Environment variables loaded successfully!")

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

search_tool.invoke({"query": "Give me the latest news on AI"})

@tool
def get_weather_data(city: str) -> str:
    """
    Fetch current weather information for a city.
    """

    url = "https://api.apilayer.net/weatherstack/current"
    params = {
        "access_key": WEATHERSTACK_API_KEY,
        "query": city
    }

    response = requests.get(url, params=params)

    data = response.json()

    if "current" not in data:
        return f"Could not fetch weather data for {city}"

    return (
        f"City: {city}\n"
        f"Temperature: {data['current']['temperature']}°C\n"
        f"Weather: {data['current']['weather_descriptions'][0]}\n"
        f"Humidity: {data['current']['humidity']}%"
    )

# openrouter will choose automatically the model we are working with so we are not specifing a certain model

llm = ChatOpenRouter(
    model="openrouter/free",
    temperature=0,
    api_key=OPENROUTER_API_KEY
)

# response = llm.invoke("Tell me a joke about AI")
# print(response.content, "\n")
# print(response.response_metadata)

# ==============
# Tools
# ==============
tools = [search_tool, get_weather_data]

agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt="You are a helpful assistant. Use the search tool when you need current information and use get weather data tool when you need weather data information."
)

response = agent.invoke({
    "messages": [
        {"role": "user", "content": "Find the capital of egypt and then find its current weather."}
    ]
})

print(response["messages"][-1].content)