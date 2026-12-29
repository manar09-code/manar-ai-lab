import streamlit as st
from dotenv import load_dotenv

from ui.api_client import APIClient, APIError

load_dotenv(override=True)

st.set_page_config(
    page_title="Manar AI Lab",
    page_icon="ðŸ§ ",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_api_client():
    return APIClient()


def load_messages(api, conversation_id):
    conversation = api.get_conversation(conversation_id)
    return conversation.get("messages", [])


def initialize_state():
    defaults = {
        "active_conversation_id": None,
        "messages": [],
        "last_response": None,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


initialize_state()

st.title("Manar AI Lab")
st.caption("Your personal AI assistant powered by Qwen3, RAG, and persistent memory.")

api = None

try:
    api = get_api_client()
    health = api.health()
except APIError as exc:
    st.error(f"Backend connection failed: {exc}")
    st.info(
        "Start the FastAPI backend and verify MANAR_API_URL "
        "and MANAR_API_KEY in your .env file."
    )
    st.stop()


# Sidebar
with st.sidebar:
    st.header("System Status")
    st.success("Backend API online")

    try:
        readiness = api.readiness()

        if readiness.get("status") == "not_ready":
            st.warning("AI agent is not ready.")
            if st.button("Initialize AI agent", use_container_width=True):
                with st.spinner("Initializing model..."):
                    try:
                        api.warmup()
                        st.success("Agent initialized.")
                        st.rerun()
                    except APIError as exc:
                        st.error(str(exc))
        else:
            st.success("AI agent ready")
    except APIError as exc:
        st.warning(f"Readiness check failed: {exc}")

    st.divider()
    st.header("Conversations")

    if st.button("ï¼‹ New chat", use_container_width=True):
        try:
            conversation = api.create_conversation()
            st.session_state.active_conversation_id = conversation["id"]
            st.session_state.messages = []
            st.session_state.last_response = None
            st.rerun()
        except APIError as exc:
            st.error(str(exc))

    try:
        conversations = api.list_conversations()
    except APIError as exc:
        conversations = []
        st.error(f"Could not load conversations: {exc}")

    if conversations:
        conversation_ids = [item["id"] for item in conversations]

        if st.session_state.active_conversation_id not in conversation_ids:
            st.session_state.active_conversation_id = conversation_ids[0]
            st.session_state.messages = load_messages(
                api, conversation_ids[0]
            )

        labels = {
            item["id"]: (
                item.get("title")
                or "New conversation"
            )
            for item in conversations
        }

        selected_id = st.selectbox(
            "Conversation history",
            options=conversation_ids,
            index=conversation_ids.index(
                st.session_state.active_conversation_id
            ),
            format_func=lambda value: labels.get(value, "Conversation"),
        )

        if selected_id != st.session_state.active_conversation_id:
            try:
                st.session_state.active_conversation_id = selected_id
                st.session_state.messages = load_messages(api, selected_id)
                st.session_state.last_response = None
                st.rerun()
            except APIError as exc:
                st.error(str(exc))

        with st.expander("Conversation settings"):
            st.caption(f"ID: {st.session_state.active_conversation_id}")

            confirm_delete = st.checkbox("Confirm deletion")

            if st.button(
                "Delete conversation",
                disabled=not confirm_delete,
                use_container_width=True,
            ):
                try:
                    api.delete_conversation(
                        st.session_state.active_conversation_id
                    )
                    st.session_state.active_conversation_id = None
                    st.session_state.messages = []
                    st.session_state.last_response = None
                    st.rerun()
                except APIError as exc:
                    st.error(str(exc))
    else:
        st.caption("No conversations yet.")

    st.divider()
    st.caption("Manar AI Lab Â· Local inference")


# Main chat
if not st.session_state.messages:
    st.markdown("### Start a conversation")
    st.write(
        "Ask questions about your documents, retrieve information "
        "through RAG, or use the available AI tools."
    )

for message in st.session_state.messages:
    role = message.get("role", "assistant")

    if role not in ("user", "assistant"):
        continue

    with st.chat_message(role):
        st.markdown(message.get("content", ""))


if st.session_state.last_response:
    response = st.session_state.last_response

    with st.expander("Last response details"):
        st.write(f"Tool used: {response.get('tool_used') or 'None'}")
        st.write(f"Tool calls: {response.get('tool_calls', 0)}")
        st.write(
            f"Generation time: "
            f"{response.get('generation_time', 0):.2f} seconds"
        )
        st.write(
            f"Peak VRAM: {response.get('peak_vram_gb', 0):.2f} GB"
        )

        tool_history = response.get("tool_history", [])
        if tool_history:
            st.json(tool_history)


prompt = st.chat_input("Message Manar AI Lab...")

if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)

    try:
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = api.send_message(
                    question=prompt,
                    conversation_id=st.session_state.active_conversation_id,
                )

                st.markdown(response["answer"])

        st.session_state.active_conversation_id = response["conversation_id"]
        st.session_state.messages = load_messages(
            api,
            response["conversation_id"],
        )
        st.session_state.last_response = response
        st.rerun()

    except APIError as exc:
        st.error(f"Request failed: {exc}")
