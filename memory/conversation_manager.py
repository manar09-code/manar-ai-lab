
import uuid

from memory.database import MemoryDatabase


class ConversationManager:
    """Manage conversations and their persistent message history."""

    def __init__(self, database=None):
        self.database = database or MemoryDatabase()

    def create_conversation(self, title=None):
        """Create a conversation and return its unique ID."""
        conversation_id = str(uuid.uuid4())

        with self.database.connect() as connection:
            connection.execute(
                """
                INSERT INTO conversations (id, title)
                VALUES (?, ?)
                """,
                (conversation_id, title),
            )

        return conversation_id

    def add_message(self, conversation_id, role, content):
        """Store a user or assistant message."""
        if role not in ("user", "assistant"):
            raise ValueError("Role must be 'user' or 'assistant'.")

        if not isinstance(content, str) or not content.strip():
            raise ValueError("Message content cannot be empty.")

        with self.database.connect() as connection:
            conversation = connection.execute(
                "SELECT id, title FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()

            if conversation is None:
                raise ValueError("Conversation not found.")

            connection.execute(
                """
                INSERT INTO messages (conversation_id, role, content)
                VALUES (?, ?, ?)
                """,
                (conversation_id, role, content),
            )

            if role == "user" and not conversation["title"]:
                title = content.strip().replace("\n", " ")[:60]

                connection.execute(
                    """
                    UPDATE conversations
                    SET title = ?, updated_at = CURRENT_TIMESTAMP
                    WHERE id = ?
                    """,
                    (title, conversation_id),
                )
            else:
                connection.execute(
                    """
                    UPDATE conversations
                    SET updated_at = CURRENT_TIMESTAMP
                    WHERE id = ?
                    """,
                    (conversation_id,),
                )

    def get_history(self, conversation_id, limit=20):
        """Return recent messages in chronological order."""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("Limit must be a positive integer.")

        with self.database.connect() as connection:
            conversation = connection.execute(
                "SELECT id FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()

            if conversation is None:
                raise ValueError("Conversation not found.")

            rows = connection.execute(
                """
                SELECT role, content, created_at
                FROM messages
                WHERE conversation_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (conversation_id, limit),
            ).fetchall()

        return [
            {
                "role": row["role"],
                "content": row["content"],
                "created_at": row["created_at"],
            }
            for row in reversed(rows)
        ]

    def get_conversation(self, conversation_id):
        """Return conversation metadata or None if it does not exist."""
        with self.database.connect() as connection:
            row = connection.execute(
                """
                SELECT id, title, created_at, updated_at
                FROM conversations
                WHERE id = ?
                """,
                (conversation_id,),
            ).fetchone()

        return dict(row) if row else None

    def add_exchange(self, conversation_id, user_content, assistant_content):
        """Store a complete user/assistant exchange atomically."""
        for content in (user_content, assistant_content):
            if not isinstance(content, str) or not content.strip():
                raise ValueError("Message content cannot be empty.")

        with self.database.connect() as connection:
            conversation = connection.execute(
                "SELECT id, title FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()

            if conversation is None:
                raise ValueError("Conversation not found.")

            connection.executemany(
                """
                INSERT INTO messages (conversation_id, role, content)
                VALUES (?, ?, ?)
                """,
                [
                    (conversation_id, "user", user_content),
                    (conversation_id, "assistant", assistant_content),
                ],
            )

            title = conversation["title"]

            if not title:
                title = user_content.strip().replace("\n", " ")[:60]

            connection.execute(
                """
                UPDATE conversations
                SET title = ?, updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (title, conversation_id),
            )


    def list_conversations(self, limit=50):
        """Return the most recently updated conversations."""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("Limit must be a positive integer.")

        with self.database.connect() as connection:
            rows = connection.execute(
                """
                SELECT
                    id,
                    title,
                    created_at,
                    updated_at
                FROM conversations
                ORDER BY updated_at DESC, id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return [dict(row) for row in rows]

    def delete_conversation(self, conversation_id):
        """Delete a conversation and its messages."""
        with self.database.connect() as connection:
            cursor = connection.execute(
                "DELETE FROM conversations WHERE id = ?",
                (conversation_id,),
            )

        return cursor.rowcount > 0
