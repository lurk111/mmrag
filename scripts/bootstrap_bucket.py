from app.core.config import settings
from app.services.storage import get_s3_client


def main():
    s3 = get_s3_client()

    placeholders = [
        "raw/.keep",
        "processed/.keep",
        "datasets/.keep",
        "checkpoints/.keep",
        "reports/.keep",
    ]

    for key in placeholders:
        s3.put_object(Bucket=settings.s3_bucket, Key=key, Body=b"")

    print("Bucket prefixes initialized:")
    for key in placeholders:
        print(" -", key)


if __name__ == "__main__":
    main()