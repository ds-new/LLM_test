"""mmlu_v2.py -- MMLU re-run with a longer reply budget (deviation 15 addendum, 12-06): the 8-token cap of the first
run cut off 17-44 % of the replies before the letter. Same questions, same prompt; max_tokens 256; the letter is read
from 'answer ... is X' (last match), else a reply that starts with the letter, else the last stand-alone A-D.
Usage: same arguments as gen_bench.py (run / pair)."""
import re
import gen_bench as G


def letter(text):
    m = re.findall(r"(?i:answer)(?:\s+to\s+this\s+question)?\s*(?:is|:)\s*\(?([ABCD])\b", text)
    if m:
        return m[-1]
    m = re.match(r"\s*\(?([ABCD])\)?\s*(?:[.:)]|$|\n)", text)
    if m:
        return m.group(1)
    m = re.findall(r"\b([ABCD])\b", text)
    return m[-1] if m else None


_prompt = G.prompt


def prompt(task, r):
    t, mx = _prompt(task, r)
    return (t, 256) if task == "mmlu" else (t, mx)


G.prompt, G.extract_letter = prompt, letter
if __name__ == "__main__":
    G.main()
