"""Use a trained adapter: python -m adapterforge.predict adapters/n8000 "đặt báo thức lúc sáu giờ sáng mai" """
from __future__ import annotations

import json
import sys

from .data import tidy
from .model import BASE, generate, load, prompt
from .score import pairs, plain, read_output


class Extractor:
    def __init__(self, adapter: str, base: str = BASE):
        self.tokenizer, self.model = load(adapter, base)

    def __call__(self, text: str) -> dict | None:
        text = tidy(text)
        answer = read_output(generate(self.tokenizer, self.model, [prompt(text)])[0])
        if answer is None:
            return None
        return answer | {"not_in_request": sorted(value for _, value in pairs(answer["slots"]) if value not in plain(text))}


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    print(json.dumps(Extractor(sys.argv[1])(sys.argv[2]), ensure_ascii=False))


if __name__ == "__main__":
    main()
