"""Search the local Star Rail Wiki directory; Python standard library only."""

import argparse
import json
import unicodedata
from pathlib import Path


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return "".join(char for char in text if char.isalnum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("keywords", nargs="+", help="All keywords must match")
    parser.add_argument("--category", default="", help="Category substring, e.g. 任务 or 战利品")
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--json", action="store_true", help="Include tags, source and image URLs")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    terms = [normalize(word) for word in args.keywords]
    category = normalize(args.category)
    index = Path(__file__).resolve().parents[1] / "references" / "wiki-entries.jsonl"
    matches = []
    with index.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            title = normalize(row["title"])
            text = normalize(" ".join([row["title"], row["category"], row.get("alias", ""), row.get("summary", ""), *row.get("tags", [])]))
            if category not in normalize(row["category"]) or not all(term in text for term in terms):
                continue
            score = sum(3 if term == title else 2 if term in title else 0 for term in terms)
            matches.append((score, row))
    matches.sort(key=lambda item: -item[0])
    unique = {}
    for _, row in matches:
        unique.setdefault((row["title"], row["url"]), row)
    rows = list(unique.values())[:args.limit]
    if args.json:
        print(json.dumps({"total": len(unique), "results": rows}, ensure_ascii=False, indent=2))
    else:
        print(f"匹配 {len(unique)} 条，显示 {len(rows)} 条；正文请打开原链接核对。")
        for row in rows:
            print(f"[{row['kind']}] {row['title']}\n  {row['category']}\n  {row['url']}")
            if row.get("tags"):
                print("  标签：" + "、".join(row["tags"]))
            if row.get("images"):
                print(f"  本节有 {len(row['images'])} 张图；--json 可查看图片链接。")


if __name__ == "__main__":
    main()
