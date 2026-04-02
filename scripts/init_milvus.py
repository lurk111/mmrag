import argparse

from app.services.milvus_store import ensure_chunks_collection


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--drop-old", action="store_true")
    args = parser.parse_args()

    collection = ensure_chunks_collection(drop_old=args.drop_old)
    print("Milvus collection ready.")
    print("Collection name:", collection.name)


if __name__ == "__main__":
    main()