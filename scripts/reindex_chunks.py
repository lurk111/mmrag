import argparse

from app.db.session import SessionLocal
from app.services.indexing import index_chunks
from app.services.milvus_store import ensure_chunks_collection


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset-id", default=None)
    parser.add_argument("--kb-id", default=None)
    parser.add_argument("--drop-old", action="store_true")
    args = parser.parse_args()

    ensure_chunks_collection(drop_old=args.drop_old)

    db = SessionLocal()
    try:
        result = index_chunks(db=db, asset_id=args.asset_id, kb_id=args.kb_id)
        print(result)
    finally:
        db.close()


if __name__ == "__main__":
    main()