from sqlalchemy import inspect, text

import app.models  # noqa
from app.db.base import Base
from app.db.session import engine


DEFAULT_KB_ID = "00000000-0000-0000-0000-000000000001"
DEFAULT_KB_NAME = "default-kb"
DEFAULT_KB_DESC = "Default knowledge base for existing assets"


def column_exists(conn, table_name: str, column_name: str) -> bool:
    inspector = inspect(conn)
    cols = inspector.get_columns(table_name)
    return any(c["name"] == column_name for c in cols)


def main():
    with engine.begin() as conn:
        # 创建新表（对新表有效，对老表不会加新列）
        Base.metadata.create_all(bind=conn)

        # 如果 assets 还没有 kb_id，则补这个列
        if not column_exists(conn, "assets", "kb_id"):
            conn.execute(text("ALTER TABLE assets ADD COLUMN kb_id VARCHAR(36)"))

        # 索引
        conn.execute(text("CREATE INDEX IF NOT EXISTS ix_assets_kb_id ON assets (kb_id)"))

        # 默认知识库
        conn.execute(
            text(
                """
                INSERT INTO knowledge_bases (id, name, description, is_default, status)
                VALUES (:id, :name, :description, true, 'active')
                ON CONFLICT (id) DO NOTHING
                """
            ),
            {
                "id": DEFAULT_KB_ID,
                "name": DEFAULT_KB_NAME,
                "description": DEFAULT_KB_DESC,
            },
        )

        # 历史资产全部归入默认知识库
        conn.execute(
            text("UPDATE assets SET kb_id = :kb_id WHERE kb_id IS NULL"),
            {"kb_id": DEFAULT_KB_ID},
        )

    print("Multi-KB migration finished.")
    print(f"default_kb_id = {DEFAULT_KB_ID}")
    print(f"default_kb_name = {DEFAULT_KB_NAME}")


if __name__ == "__main__":
    main()