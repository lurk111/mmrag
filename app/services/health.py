from sqlalchemy import text
from redis import Redis
from pymilvus import connections, utility

from app.core.config import settings
from app.db.session import engine
from app.services.storage import get_s3_client


def run_health_checks():
    services = {}

    # PostgreSQL
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        services["postgresql"] = {"ok": True, "detail": "connected"}
    except Exception as e:
        services["postgresql"] = {"ok": False, "detail": str(e)}

    # Redis
    try:
        redis_client = Redis.from_url(settings.redis_url, decode_responses=True)
        redis_client.ping()
        services["redis"] = {"ok": True, "detail": "connected"}
    except Exception as e:
        services["redis"] = {"ok": False, "detail": str(e)}

    # Milvus
    try:
        alias = "healthcheck"
        if settings.milvus_token:
            connections.connect(alias=alias, uri=settings.milvus_uri, token=settings.milvus_token)
        else:
            connections.connect(alias=alias, uri=settings.milvus_uri)

        version = utility.get_server_version(using=alias)
        services["milvus"] = {"ok": True, "detail": f"version={version}"}
        connections.disconnect(alias=alias)
    except Exception as e:
        services["milvus"] = {"ok": False, "detail": str(e)}

    # Object Storage
    try:
        s3 = get_s3_client()
        s3.list_objects_v2(Bucket=settings.s3_bucket, MaxKeys=1)
        services["object_storage"] = {"ok": True, "detail": f"bucket={settings.s3_bucket}"}
    except Exception as e:
        services["object_storage"] = {"ok": False, "detail": str(e)}

    overall_ok = all(item["ok"] for item in services.values())

    return {
        "ok": overall_ok,
        "services": services,
    }