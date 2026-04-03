from sqlalchemy import inspect, text

import app.models  # noqa
from app.db.base import Base
from app.db.session import engine


def column_exists(conn, table_name: str, column_name: str) -> bool:
    inspector = inspect(conn)
    cols = inspector.get_columns(table_name)
    return any(c["name"] == column_name for c in cols)


def main():
    with engine.begin() as conn:
        Base.metadata.create_all(bind=conn)

        if not column_exists(conn, "assets", "index_status"):
            conn.execute(text("ALTER TABLE assets ADD COLUMN index_status VARCHAR(50)"))
        if not column_exists(conn, "assets", "last_indexed_at"):
            conn.execute(text("ALTER TABLE assets ADD COLUMN last_indexed_at TIMESTAMP NULL"))

        conn.execute(text("CREATE INDEX IF NOT EXISTS ix_assets_index_status ON assets (index_status)"))

        conn.execute(
            text(
                """
                UPDATE assets
                SET index_status = CASE
                    WHEN status = 'processed' THEN 'indexed'
                    ELSE 'not_indexed'
                END
                WHERE index_status IS NULL
                """
            )
        )

    print("Asset index status migration finished.")


if __name__ == "__main__":
    main()