import json
from pathlib import Path


BASELINE = Path("reports/eval/rag_eval_report.json")
SFT = Path("reports/eval/rag_eval_sft_report.json")


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    base = load_json(BASELINE)
    sft = load_json(SFT)

    result = {
        "baseline": {
            "pass_rate": base["pass_rate"],
            "citation_pass_rate": base["citation_pass_rate"],
            "avg_keyword_recall": base["avg_keyword_recall"],
        },
        "sft": {
            "pass_rate": sft["pass_rate"],
            "citation_pass_rate": sft["citation_pass_rate"],
            "avg_keyword_recall": sft["avg_keyword_recall"],
        },
        "delta": {
            "pass_rate": sft["pass_rate"] - base["pass_rate"],
            "citation_pass_rate": sft["citation_pass_rate"] - base["citation_pass_rate"],
            "avg_keyword_recall": sft["avg_keyword_recall"] - base["avg_keyword_recall"],
        }
    }

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()