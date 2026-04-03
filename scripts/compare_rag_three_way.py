import json
from pathlib import Path


BASELINE = Path("reports/eval/rag_eval_report.json")
SFT = Path("reports/eval/rag_eval_sft_report.json")
DPO = Path("reports/eval/rag_eval_dpo_report.json")


def load_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"missing report file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    base = load_json(BASELINE)
    sft = load_json(SFT)
    dpo = load_json(DPO)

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
        "dpo": {
            "pass_rate": dpo["pass_rate"],
            "citation_pass_rate": dpo["citation_pass_rate"],
            "avg_keyword_recall": dpo["avg_keyword_recall"],
        },
        "delta_sft_vs_baseline": {
            "pass_rate": sft["pass_rate"] - base["pass_rate"],
            "citation_pass_rate": sft["citation_pass_rate"] - base["citation_pass_rate"],
            "avg_keyword_recall": sft["avg_keyword_recall"] - base["avg_keyword_recall"],
        },
        "delta_dpo_vs_sft": {
            "pass_rate": dpo["pass_rate"] - sft["pass_rate"],
            "citation_pass_rate": dpo["citation_pass_rate"] - sft["citation_pass_rate"],
            "avg_keyword_recall": dpo["avg_keyword_recall"] - sft["avg_keyword_recall"],
        },
        "delta_dpo_vs_baseline": {
            "pass_rate": dpo["pass_rate"] - base["pass_rate"],
            "citation_pass_rate": dpo["citation_pass_rate"] - base["citation_pass_rate"],
            "avg_keyword_recall": dpo["avg_keyword_recall"] - base["avg_keyword_recall"],
        }
    }

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
