"""Freeze a balanced set of public prefixes once, before running any benchmark."""

import json
import random
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

from transformers import AutoTokenizer

from models import CACHE_DIR, REVISIONS, TARGET

SOURCES = {
    "code": ("openai/openai_humaneval", "openai_humaneval", "test", "prompt"),
    "fact": ("fancyzhx/ag_news", "default", "test", "text"),
    "story": ("roneneldan/TinyStories", "default", "validation", "text"),
}


def main():
    tokenizer = AutoTokenizer.from_pretrained(TARGET, revision=REVISIONS[TARGET], cache_dir=CACHE_DIR)
    rng = random.Random(42)
    prompts = []
    for task, (dataset, config, split, field) in SOURCES.items():
        query = urlencode(dict(dataset=dataset, config=config, split=split))
        with urlopen("https://datasets-server.huggingface.co/first-rows?" + query) as response:
            rows = json.load(response)["rows"]
        candidates = []
        for item in rows[:100]:
            text = item["row"][field].lstrip()
            ids = tokenizer.encode(text, add_special_tokens=False)
            if len(ids) < (48 if task == "code" else 64):
                continue
            # End code prompts at the function body, keeping the whole signature.
            if task == "code" and len(ids) > 80:
                continue
            prefix = text if task == "code" else tokenizer.decode(
                ids[:48], clean_up_tokenization_spaces=False
            )
            if "\ufffd" not in prefix:
                candidates.append({"id": f"{task}-{item['row_idx']}", "task": task, "text": prefix})
        prompts.extend(rng.sample(candidates, 8))
    Path("prompts.json").write_text(json.dumps(prompts, indent=2, ensure_ascii=False) + "\n",
                                    encoding="utf-8")


if __name__ == "__main__":
    main()
