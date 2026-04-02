from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core.config import settings


def build_sqlalchemy_dsn(raw_dsn: str) -> str:
    """
    把普通的 postgresql:// DSN 转成 SQLAlchemy 使用 psycopg3 的 DSN
    """
    if raw_dsn.startswith("postgresql://"):
        return raw_dsn.replace("postgresql://", "postgresql+psycopg://", 1)
    return raw_dsn


engine = create_engine(
    build_sqlalchemy_dsn(settings.postgres_dsn),
    pool_pre_ping=True,
)

SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False,
    expire_on_commit=False,
)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()