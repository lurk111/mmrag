import app.models  # noqa: F401
from app.db.base import Base
from app.db.session import engine


def main():
    Base.metadata.create_all(bind=engine)
    print("Database tables created successfully.")
    print("Tables:", list(Base.metadata.tables.keys()))


if __name__ == "__main__":
    main()