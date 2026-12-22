"""The other people in a prompt: the ones no trigger names, as phrases of the prompt.

Krea 2's text encoder (Qwen3-VL-4B, already loaded for the render) is asked, greedily and with
worked examples, to count the people in the picture and label each one TAGGED (a trigger) or OTHER
(the words that describe them). A line is kept only as a span of the prompt: the longest run of its
leading words the prompt spells, cut at a trigger or a semicolon. A TAGGED line that names no
trigger counts as OTHER, because the model labels some other people that way, and a phrase right
after a trigger ("ohwx_anna, a woman,") is dropped, because it describes the character.

It can miss someone, crowds and groups most often, or keep a wrong phrase. The README's numbers
were measured with this exact prompt and parsing, so measure again after changing either.
"""
import re

SYSTEM = """You read image prompts. A prompt shows one or more characters, given by their tags, and often other people.
First write how many people or groups of people are in the picture, counting the tagged characters, as COUNT: n.
Then list each of them once, one per line, as TAGGED or OTHER.
- TAGGED: a character with a tag. Write only the tag.
- OTHER: anyone in the picture without a tag, even if only part of them is in frame: a partner, a second woman, a passer-by, a crowd. Copy the words that describe their looks and clothes, word for word from the prompt, without what they do or where they are.
- Someone who takes the photo or stands outside the frame is not in the picture. Objects, places, animals and styles are not people.
- Words that count a tagged character too ("two women", "a couple") are not another person."""

SHOTS = [
    ("tag: mira_x1", "mira_x1 in a blue raincoat waits at a bus stop with a tall man in a grey suit and an old lady holding an umbrella, rain, neon signs.",
     "COUNT: 3\nTAGGED: mira_x1\nOTHER: a tall man in a grey suit\nOTHER: an old lady"),
    ("tag: mira_x1", "Portrait of mira_x1, a woman with long silver hair and a nose ring, in a leather coat, city lights behind her.",
     "COUNT: 1\nTAGGED: mira_x1"),
    ("tag: mira_x1", "A photo taken by Dan, her husband, at a beach bar: mira_x1 in a yellow sundress raises a cocktail while a bartender "
     "with a grey beard polishes glasses behind her, sunset, disposable camera look.",
     "COUNT: 2\nTAGGED: mira_x1\nOTHER: a bartender with a grey beard"),
    ("tag: mira_x1", "Two women kissing on a sofa, faces close: mira_x1, a woman with a red bob, and a tall Black woman with long box "
     "braids in a white tank top, her hand on mira_x1's cheek, a lamp and a framed poster behind them.",
     "COUNT: 2\nTAGGED: mira_x1\nOTHER: a tall Black woman with long box braids in a white tank top"),
    ("tags: mira_x1, jon_k2", "Two friends at a market, mira_x1 and jon_k2 laughing, while a crowd of shoppers passes behind them.",
     "COUNT: 3\nTAGGED: mira_x1\nTAGGED: jon_k2\nOTHER: a crowd of shoppers"),
    ("tag: mira_x1", "Mira (mira_x1) leans against Tom, a tanned man in a white linen shirt, only his torso in frame, laughing at his joke.",
     "COUNT: 2\nTAGGED: mira_x1\nOTHER: a tanned man in a white linen shirt"),
]

MAX_LENGTH = 160


def chat(tags: list[str], prompt: str) -> str:
    """The finder's whole conversation in Qwen's chat template, ending where the
    assistant's answer starts."""
    text = f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
    head = ("tag: " if len(tags) == 1 else "tags: ") + ", ".join(tags)
    for shot_head, shot, answer in [*SHOTS, (head, prompt, None)]:
        text += f"<|im_start|>user\n{shot_head}\nprompt: {shot}<|im_end|>\n<|im_start|>assistant\n"
        if answer is not None:
            text += f"{answer}<|im_end|>\n"
    return text


def leading_span(line: str, prompt: str) -> str | None:
    """The longest run of `line`'s leading words (two or more) that the prompt
    spells, as the prompt spells it; or `line` itself when it is one word the
    prompt has (a name)."""
    words = line.replace(",", " , ").split()
    for size in range(len(words), 1, -1):
        pattern = "".join(re.escape(w) if w == "," else (r"\s+" if i else "") + re.escape(w)
                          for i, w in enumerate(words[:size]))
        found = re.search(pattern, prompt, re.I)
        if found:
            return found.group(0).rstrip(", ")
    if len(words) == 1:
        found = re.search(r"\b" + re.escape(words[0]) + r"\b", prompt)
        return found.group(0) if found else None
    return None


def hers(phrase: str, prompt: str, tags: list[str]) -> bool:
    """The phrase stands right after a tag ("ohwx_anna, a woman,"), so it describes
    the character."""
    at = prompt.find(phrase)
    return at >= 0 and any(re.search(rf"{re.escape(tag)}\)?[\s,]*$", prompt[:at]) for tag in tags)


def phrases(answer: str, prompt: str, tags: list[str]) -> list[str]:
    """The other people in the model's answer, as spans of the prompt."""
    kept = []
    for line in answer.splitlines():
        head, _, rest = line.partition(":")
        rest = rest.strip()
        if head.strip().upper() not in ("TAGGED", "OTHER") or not rest or rest in tags:
            continue
        for cut in (";", *tags):
            rest = rest.split(cut)[0]
        found = leading_span(rest.strip().rstrip(".,"), prompt)
        if found and not hers(found, prompt, tags) and found not in kept:
            kept.append(found)
    return kept


def split_triggers(triggers: str) -> list[str]:
    return [t.strip() for t in re.split(r"[,\n]", triggers) if t.strip()]


def find_others(clip, text: str, tags: list[str]) -> list[str]:
    tokens = clip.tokenize(chat(tags, text), skip_template=True, min_length=1)
    ids = clip.generate(tokens, do_sample=False, max_length=MAX_LENGTH, repetition_penalty=1.0, seed=0)
    answer = clip.decode(ids)
    return phrases(answer, text, tags)
