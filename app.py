import os
import uuid

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from backend import chatbot, checkpoint, ingest_rag_document

UPLOAD_DIR = "uploads"


def new_chat():
    st.session_state.thread_id = str(uuid.uuid4())


def select_thread(thread_id):
    st.session_state.thread_id = thread_id


def decide(thread_id, interrupt_id, answer):
    # remembered here, then sent to the graph during the rerun that follows the click
    st.session_state.decision = (thread_id, interrupt_id, answer)


def get_config(thread_id):
    return {"configurable": {"thread_id": thread_id}}


def load_thread_ids():
    # every thread saved in the database, most recently used first
    ids = [item.config["configurable"]["thread_id"] for item in checkpoint.list(None)]
    return list(dict.fromkeys(ids))


def load_state(thread_id):
    # returns the saved messages and any approvals the graph is waiting for
    state = chatbot.get_state(get_config(thread_id))
    return state.values.get("messages", []), state.interrupts


def get_title(thread_id):
    # a thread is named after its first message
    messages, _ = load_state(thread_id)
    return messages[0].content[:30] if messages else "New chat"


def ingest_pdf(uploaded_file):
    # keep the PDF on disk so the answers can cite its file name
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    path = os.path.join(UPLOAD_DIR, os.path.basename(uploaded_file.name))
    with open(path, "wb") as file:
        file.write(uploaded_file.getbuffer())
    ingest_rag_document(path)


def show_tool_result(container, message):
    with container.expander(f"🔧 Used tool: {message.name}"):
        st.code(str(message.content), language=None, wrap_lines=True)


def show_history(messages):
    assistant = None
    for message in messages:
        if message.type == "human":
            with st.chat_message("user"):
                st.markdown(message.content)
            assistant = None
            continue

        # tool results and the answer that follows share one assistant bubble
        if message.type == "ai" and not message.content:
            continue
        if assistant is None:
            assistant = st.chat_message("assistant")
        if message.type == "tool":
            show_tool_result(assistant, message)
        else:
            assistant.markdown(message.content)


def stream_reply(graph_input, thread_id, tool_area):
    # graph_input is either a new message or a Command that resumes after approval
    for chunk, _ in chatbot.stream(
        graph_input,
        config=get_config(thread_id),
        stream_mode="messages",
    ):
        if isinstance(chunk, ToolMessage):
            show_tool_result(tool_area, chunk)
        elif isinstance(chunk, AIMessage) and chunk.content:
            # only the model's text goes into the answer, not raw tool output
            yield chunk.content


def run_graph(graph_input, thread_id):
    with st.chat_message("assistant"):
        tool_area = st.container()
        try:
            with st.spinner("Thinking..."):
                st.write_stream(stream_reply(graph_input, thread_id, tool_area))
        except Exception as error:
            st.error(f"Could not get a reply: {error}")
            return
    # redraw from the saved state, which also shows any new approval request
    st.rerun()


st.set_page_config(page_title="Agentic Chatbot (Human in the Loop)", page_icon="🙋")
st.title("🙋 Agentic Chatbot with Approval")

if "thread_id" not in st.session_state:
    new_chat()
if "documents" not in st.session_state:
    st.session_state.documents = {}  # file key -> file name, for this session

thread_id = st.session_state.thread_id
messages, pending = load_state(thread_id)
decision = st.session_state.pop("decision", None)

user_input = st.chat_input(
    "Approve or decline the request first..." if pending else "Ask me anything, or buy a stock...",
    disabled=bool(pending),
)

with st.sidebar:
    st.header("📄 Documents")
    uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

    if uploaded_file:
        # a rerun happens on every click, so only process each file once
        file_key = f"{uploaded_file.name}-{uploaded_file.size}"
        if file_key not in st.session_state.documents:
            with st.spinner(f"Reading {uploaded_file.name}..."):
                try:
                    ingest_pdf(uploaded_file)
                except Exception as error:
                    st.error(f"Could not process the PDF: {error}")
                else:
                    st.session_state.documents[file_key] = uploaded_file.name

    for name in st.session_state.documents.values():
        st.caption(f"✅ {name}")
    if not st.session_state.documents:
        st.caption("No PDF added in this session.")

    st.divider()
    st.button("➕ New chat", on_click=new_chat, use_container_width=True)
    st.header("Chats")

    thread_ids = load_thread_ids()
    # a new chat is not in the database until its first message
    if thread_id not in thread_ids:
        thread_ids.insert(0, thread_id)

    for tid in thread_ids:
        title = get_title(tid)
        if tid == thread_id and title == "New chat" and user_input:
            title = user_input[:30]
        st.button(
            title,
            key=tid,
            on_click=select_thread,
            args=(tid,),
            type="primary" if tid == thread_id else "secondary",
            use_container_width=True,
        )

# redraw the selected conversation on every rerun
show_history(messages)

if decision and decision[0] == thread_id and pending:
    # resume the paused graph with the human's answer
    _, interrupt_id, answer = decision
    run_graph(Command(resume={interrupt_id: answer}), thread_id)

elif pending:
    # one request at a time; any others are asked afterwards
    request = pending[0]
    with st.chat_message("assistant"):
        with st.container(border=True):
            st.markdown("**✋ Approval needed**")
            st.write(str(request.value).replace("(yes/no):", "").strip())
            approve, decline = st.columns(2)
            approve.button(
                "✅ Approve",
                key=f"approve-{request.id}",
                on_click=decide,
                args=(thread_id, request.id, "yes"),
                type="primary",
                use_container_width=True,
            )
            decline.button(
                "❌ Decline",
                key=f"decline-{request.id}",
                on_click=decide,
                args=(thread_id, request.id, "no"),
                use_container_width=True,
            )

elif user_input:
    with st.chat_message("user"):
        st.markdown(user_input)
    run_graph({"messages": [HumanMessage(content=user_input)]}, thread_id)
