import os
from typing import TypedDict,Annotated
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.messages import HumanMessage,SystemMessage,BaseMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_tavily import TavilySearch
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode,tools_condition
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import interrupt,Command
import sqlite3
import math
import requests
from types import SimpleNamespace

load_dotenv()

llm = ChatOpenAI(
    base_url="https://api.meshapi.ai/v1",
    model="openai/gpt-4.1-mini"
)

embedding = OpenAIEmbeddings(
    base_url="https://api.meshapi.ai/v1",
    model="openai/text-embedding-3-small"
)

DB_PATH = "./chroma_db"
COLLECTION_NAME = "rag_collection"

def ingest_rag_document(file_path):
    loader = PyPDFLoader(file_path)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size = 800, chunk_overlap = 150)
    chunks = splitter.split_documents(docs)
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedding,
        persist_directory=DB_PATH
    )
    vector_store.add_documents(chunks)

def get_retriever(k=4):
    """Open the saved vector store and return it as a retriever.

    k: number of chunks returned per question.
    Returns None if no document has been ingested yet.
    """
    if not os.path.isdir(DB_PATH):
        return None

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedding,
        persist_directory=DB_PATH
    )
    return vector_store.as_retriever(search_type="similarity", search_kwargs={"k": k})


# rag tool
@tool
def rag_tool(query: str) -> str:
    """
    Retrieve relevant information from the PDF document.

    Use this tool when the user asks factual or conceptual questions
    that may be answered using the stored PDF documents.

    Args:
        query: The question or search query used to retrieve PDF content.
    """

    retriever = get_retriever()
    if retriever is None:
        return "No document has been uploaded yet."
    documents = retriever.invoke(query)

    if not documents:
        return "No relevant information found in the pdf"

    formatted_docs = []

    for index, doc in enumerate(documents, start=1):
        source = doc.metadata.get("source", "Unknown Source")
        page = doc.metadata.get("page", "Unknown Page")

        formatted_docs.append(
            f"Document {index}\n"
            f"Source {source}\n"
            f"Page {page}\n"
            f"Content: {doc.page_content}"
        )

    return "\n\n".join(formatted_docs)

# search tool
search_tool = TavilySearch(
    max_results = 5,
    topic = "general",
    search_depth = "advanced"
)

# only these names can be used inside an expression
SAFE_NAMES = {
    "math": SimpleNamespace(sqrt=math.sqrt, log=math.log, sin=math.sin, cos=math.cos,
                            tan=math.tan, pow=math.pow, pi=math.pi, e=math.e),
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
}


@tool
def calculator(expression: str) -> str:
    """
    Useful for simple math calculations.
    Input should be a valid math expression.
    Example: 2 + 2, math.sqrt(16), 10 * 5
    """
    # "_" blocks tricks like ().__class__, "**" blocks huge numbers like 9**9**9 (use math.pow)
    if "_" in expression or "**" in expression or len(expression) > 100:
        return "Calculation error: unsupported expression"

    try:
        result = eval(expression, {"__builtins__": {}}, SAFE_NAMES)
        return str(result)
    except Exception as e:
        return f"Calculation error: {e}"
    

@tool
def get_stock_price(symbol: str) -> dict:
    """Get the latest stock price for a ticker symbol.

    Args:
        symbol: Stock ticker symbol, for example "IBM", "AAPL" or "TSLA".
    """
    params = {
        "function": "GLOBAL_QUOTE",
        "symbol": symbol,
        # the "demo" key only works for a few examples such as IBM
        "apikey": os.getenv("ALPHAVANTAGE_API_KEY", "demo"),
    }

    try:
        response = requests.get("https://www.alphavantage.co/query", params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
    except (requests.RequestException, ValueError) as error:
        # only the error type: the full message can contain the URL with your API key
        return {"error": f"Request failed: {type(error).__name__}"}

    quote = data.get("Global Quote")
    if not quote:
        return {"error": f"No data for '{symbol}'. Check the symbol, API key or daily request limit."}

    return {
        "symbol": quote["01. symbol"],
        "price": quote["05. price"],
        "change_percent": quote["10. change percent"],
        "latest_trading_day": quote["07. latest trading day"],
    }


@tool
def purchase_stock(symbol: str, quantity: int)-> dict:
    """
    Simulate purchasing a given quantity of a stock symbol.

    HUMAN-IN-THE-LOOP:
    Before confirming the purchase, this tool will interrupt
    and wait for a human decision ("yes" / anything else).
    """
    # This pauses the graph and returns control to the caller
    decision = interrupt(f"Approve buying {quantity} shares of {symbol} (yes/no): ")

    if isinstance(decision, str) and decision.lower() == "yes":
        return {
            "status": "success",
            "message": f"Purchase order placed for {quantity} shares of {symbol}",
            "symbol": symbol,
            "quantity": quantity
        }

    else:
        return {
            "status": "declined",
            "message": f"Purchase order of {quantity} shares of {symbol} declined by human",
            "symbol": symbol,
            "quantity": quantity
        }

@tool
def get_weather(location: str) -> dict:
    """Get the current weather of a location.

    Args:
        location: City or town name only, for example "London" or "Mumbai".
    """
    try:
        # step 1: turn the place name into coordinates
        geo = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": location, "count": 1},
            timeout=10,
        )
        geo.raise_for_status()
        places = geo.json().get("results")
        if not places:
            return {"error": f"Location '{location}' not found"}
        place = places[0]

        # step 2: get the weather at those coordinates
        weather = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "current": "temperature_2m,apparent_temperature,relative_humidity_2m,precipitation,wind_speed_10m",
                "timezone": "auto",
            },
            timeout=10,
        )
        weather.raise_for_status()
        current = weather.json()["current"]
    except (requests.RequestException, ValueError, KeyError) as error:
        return {"error": f"Request failed: {error}"}

    return {
        "location": f"{place['name']}, {place.get('country', '')}",
        "local_time": current["time"],
        "temperature_c": current["temperature_2m"],
        "feels_like_c": current["apparent_temperature"],
        "humidity_percent": current["relative_humidity_2m"],
        "precipitation_mm": current["precipitation"],
        "wind_speed_kmh": current["wind_speed_10m"],
    }

# Make tool list
tools = [search_tool, calculator, get_stock_price, purchase_stock, get_weather, rag_tool]


# Make the LLM tool-aware
llm_with_tools = llm.bind_tools(tools)


# State
class ChatState(TypedDict):

    messages : Annotated[list[BaseMessage], add_messages]


# Node 1
def chat_node(state: ChatState):
    """LLM node that can answer directly or call an appropriate tool."""

    system_message = SystemMessage(
        content=(
            "You are a helpful Agentic Chatbot with access to several tools.\n\n"

            "Tool usage instructions:\n"
            "- Use `rag_tool` for questions about the uploaded PDF or document. "
            "Always retrieve relevant document content before answering PDF-related questions.\n"
            "- Use `tavily_search` for current events, recent information, or information "
            "that requires an internet search.\n"
            "- Use `calculator` for mathematical calculations. Do not calculate complex "
            "expressions manually when the calculator is available.\n"
            "- Use `get_stock_price` when the user asks for the current price of a stock.\n"
            "- Use `purchase_stock` immediately when the user wants to buy a stock. "
            "It is a dummy order, so never say you cannot trade, and do not ask for "
            "confirmation in text because the tool asks the user itself.\n"
            "- Use `get_weather` when the user asks about current weather for a location.\n\n"

            "Answer general questions directly when no tool is required. "
            "Do not invent information from the uploaded document. "
            "If the user asks about a PDF but no document is available, ask them to upload a PDF. "
            "After receiving a tool result, provide a clear and helpful final answer."
        )
    )

    messages = [
        system_message,
        *state["messages"]
    ]
    response = llm_with_tools.invoke(messages)

    return {"messages": [response]}

# Node 2
tool_node = ToolNode(tools)

# Checkpoint
conn = sqlite3.connect(database="chatbot.db", check_same_thread=False)
checkpoint = SqliteSaver(conn)

# Graph
graph = StateGraph(ChatState)

# add nodes
graph.add_node("chat_node", chat_node)
graph.add_node("tools",tool_node)

# add edges
graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")

chatbot = graph.compile(checkpointer=checkpoint)

