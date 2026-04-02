import os
import sys
import uuid
from dotenv import load_dotenv

load_dotenv()

def ok(msg: str):
    print(f"[OK] {msg}")

def fail(name: str, e: Exception):
    print(f"[FAIL] {name}: {e}")
    sys.exit(1)

# PostgreSQL
try:
    import psycopg

    dsn = os.environ["POSTGRES_DSN"]
    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT current_database(), current_user;")
            db_name, user_name = cur.fetchone()

    ok(f"PostgreSQL connected -> db={db_name}, user={user_name}")
except Exception as e:
    fail("PostgreSQL", e)

# Redis
try:
    from redis import Redis

    redis_url = os.environ["REDIS_URL"]
    r = Redis.from_url(redis_url, decode_responses=True)
    pong = r.ping()

    ok(f"Redis connected -> ping={pong}")
except Exception as e:
    fail("Redis", e)

# Milvus
try:
    from pymilvus import connections, utility

    milvus_uri = os.environ["MILVUS_URI"]
    milvus_token = os.environ.get("MILVUS_TOKEN", "")

    if milvus_token:
        connections.connect(alias="default", uri=milvus_uri, token=milvus_token)
    else:
        connections.connect(alias="default", uri=milvus_uri)

    version = utility.get_server_version()
    ok(f"Milvus connected -> version={version}")
except Exception as e:
    fail("Milvus", e)

# Object Storage
try:
    import boto3
    from botocore.client import Config

    s3 = boto3.client(
        "s3",
        endpoint_url=os.environ["S3_ENDPOINT"],
        aws_access_key_id=os.environ["S3_ACCESS_KEY"],
        aws_secret_access_key=os.environ["S3_SECRET_KEY"],
        region_name=os.environ.get("S3_REGION", "us-east-1"),
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"})
    )

    bucket = os.environ["S3_BUCKET"]
    key = f"healthcheck/{uuid.uuid4().hex}.txt"
    content = b"infrastructure ok"

    s3.put_object(Bucket=bucket, Key=key, Body=content)
    obj = s3.get_object(Bucket=bucket, Key=key)
    body = obj["Body"].read().decode("utf-8")
    s3.delete_object(Bucket=bucket, Key=key)

    ok(f"Object Storage connected -> bucket={bucket}, read_back='{body}'")
except Exception as e:
    fail("Object Storage", e)

print("\nAll infrastructure checks passed.")