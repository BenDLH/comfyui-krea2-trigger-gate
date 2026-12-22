"""How the people finder asks and how it reads the answer. Pure Python."""
import importlib.util
import pathlib
import unittest

spec = importlib.util.spec_from_file_location("trigger_gate_people", pathlib.Path(__file__).parents[1] / "people.py")
people = importlib.util.module_from_spec(spec)
spec.loader.exec_module(people)

ANNA = ["ohwx_anna"]
PARK = ("A tall Black woman in her 30s with braided hair and a leather jacket walks beside the woman ohwx_anna, "
        "through a park in autumn.")


class ChatTests(unittest.TestCase):
    def test_the_chat_ends_where_the_answer_starts(self):
        text = people.chat(ANNA, PARK)
        self.assertTrue(text.startswith("<|im_start|>system\n"))
        self.assertTrue(text.endswith(
            f"<|im_start|>user\ntag: ohwx_anna\nprompt: {PARK}<|im_end|>\n<|im_start|>assistant\n"))
        self.assertEqual(text.count("<|im_start|>assistant\n"), len(people.SHOTS) + 1)
        self.assertIn("tags: a_x, b_y\n", people.chat(["a_x", "b_y"], "a_x and b_y"))

    def test_triggers_split_on_commas_and_lines(self):
        self.assertEqual(people.split_triggers(" a_x, b_y\nc_z ,"), ["a_x", "b_y", "c_z"])


class PhraseTests(unittest.TestCase):
    def check(self, answer, prompt, expected):
        self.assertEqual(people.phrases(answer, prompt, ANNA), expected)

    def test_a_line_is_kept_as_the_prompt_spells_it(self):
        self.check("COUNT: 2\nTAGGED: ohwx_anna\nOTHER: a tall black woman in her 30s with braided hair and a leather jacket",
                   PARK, ["A tall Black woman in her 30s with braided hair and a leather jacket"])

    def test_a_reworded_tail_keeps_its_leading_words(self):
        self.check("COUNT: 2\nOTHER: fully clothed shoppers browsing the shelves behind her",
                   "ohwx_anna waves while fully clothed shoppers browse the shelves behind her.", ["fully clothed shoppers"])

    def test_a_tagged_line_naming_no_trigger_is_another_person(self):
        self.check("COUNT: 2\nTAGGED: ohwx_anna\nTAGGED: Ngozi",
                   "Ngozi, a tall Nigerian woman, dances with Anna, ohwx_anna, at a wedding.", ["Ngozi"])

    def test_words_not_in_the_prompt_give_nothing(self):
        self.check("COUNT: 2\nTAGGED: ohwx_anna\nOTHER: a dragon\nTAGGED: mira_x1\nOTHER: x", PARK, [])

    def test_the_characters_own_phrase_and_text_past_a_trigger_are_dropped(self):
        self.check("COUNT: 2\nOTHER: a woman\nOTHER: a bald man; ohwx_anna laughs\nOTHER: a bald man",
                   "ohwx_anna, a woman, sits beside a bald man; ohwx_anna laughs.", ["a bald man"])

    def test_count_lines_and_chatter_are_ignored(self):
        self.check("COUNT: 1\nTAGGED: ohwx_anna\nNONE", PARK, [])


if __name__ == "__main__":
    unittest.main()
