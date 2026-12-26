
import pytest

from memory.database import MemoryDatabase
from memory.conversation_manager import ConversationManager


@pytest.fixture
def manager(tmp_path):
    """Create an isolated conversation manager for each test."""
    database = MemoryDatabase(tmp_path / "test_conversations.db")
    return ConversationManager(database)


def test_create_conversation(manager):
    conversation_id = manager.create_conversation()

    assert isinstance(conversation_id, str)
    assert len(conversation_id) == 36
    assert len(manager.list_conversations()) == 1


def test_create_conversation_with_title(manager):
    conversation_id = manager.create_conversation("Test conversation")

    conversations = manager.list_conversations()

    assert conversations[0]["id"] == conversation_id
    assert conversations[0]["title"] == "Test conversation"


def test_add_user_and_assistant_messages(manager):
    conversation_id = manager.create_conversation()

    manager.add_message(conversation_id, "user", "Hello")
    manager.add_message(conversation_id, "assistant", "Hi there!")

    history = manager.get_history(conversation_id)

    assert len(history) == 2
    assert history[0]["role"] == "user"
    assert history[0]["content"] == "Hello"
    assert history[1]["role"] == "assistant"
    assert history[1]["content"] == "Hi there!"


def test_first_user_message_sets_conversation_title(manager):
    conversation_id = manager.create_conversation()

    manager.add_message(
        conversation_id,
        "user",
        "Explain retrieval augmented generation",
    )

    conversations = manager.list_conversations()

    assert conversations[0]["title"] == (
        "Explain retrieval augmented generation"
    )


def test_add_message_rejects_invalid_role(manager):
    conversation_id = manager.create_conversation()

    with pytest.raises(ValueError, match="Role must be"):
        manager.add_message(conversation_id, "system", "Invalid role")


@pytest.mark.parametrize("content", ["", "   ", None, 123])
def test_add_message_rejects_invalid_content(manager, content):
    conversation_id = manager.create_conversation()

    with pytest.raises(ValueError, match="Message content"):
        manager.add_message(conversation_id, "user", content)


def test_add_message_rejects_unknown_conversation(manager):
    with pytest.raises(ValueError, match="Conversation not found"):
        manager.add_message("unknown-id", "user", "Hello")


def test_get_history_rejects_unknown_conversation(manager):
    with pytest.raises(ValueError, match="Conversation not found"):
        manager.get_history("unknown-id")


def test_get_history_limit(manager):
    conversation_id = manager.create_conversation()

    for number in range(5):
        manager.add_message(conversation_id, "user", f"Message {number}")

    history = manager.get_history(conversation_id, limit=2)

    assert len(history) == 2
    assert history[0]["content"] == "Message 3"
    assert history[1]["content"] == "Message 4"


@pytest.mark.parametrize("limit", [0, -1, 1.5, True])
def test_get_history_rejects_invalid_limit(manager, limit):
    conversation_id = manager.create_conversation()

    with pytest.raises(ValueError, match="Limit must be"):
        manager.get_history(conversation_id, limit=limit)


def test_list_conversations_limit(manager):
    for number in range(3):
        manager.create_conversation(f"Conversation {number}")

    assert len(manager.list_conversations(limit=2)) == 2


def test_delete_conversation(manager):
    conversation_id = manager.create_conversation()
    manager.add_message(conversation_id, "user", "Hello")

    assert manager.delete_conversation(conversation_id) is True
    assert manager.list_conversations() == []


def test_delete_unknown_conversation(manager):
    assert manager.delete_conversation("unknown-id") is False


def test_conversations_are_isolated(manager):
    first_id = manager.create_conversation()
    second_id = manager.create_conversation()

    manager.add_message(first_id, "user", "First conversation")
    manager.add_message(second_id, "user", "Second conversation")

    first_history = manager.get_history(first_id)
    second_history = manager.get_history(second_id)

    assert len(first_history) == 1
    assert len(second_history) == 1
    assert first_history[0]["content"] == "First conversation"
    assert second_history[0]["content"] == "Second conversation"


def test_database_persists_messages(tmp_path):
    database_path = tmp_path / "persistent_test.db"

    first_manager = ConversationManager(
        MemoryDatabase(database_path)
    )

    conversation_id = first_manager.create_conversation()
    first_manager.add_message(conversation_id, "user", "Persistent message")

    second_manager = ConversationManager(
        MemoryDatabase(database_path)
    )

    history = second_manager.get_history(conversation_id)

    assert len(history) == 1
    assert history[0]["content"] == "Persistent message"
