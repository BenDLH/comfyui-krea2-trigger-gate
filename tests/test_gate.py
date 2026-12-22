"""The gate's own arithmetic. Needs torch, not ComfyUI."""
import importlib.util
import pathlib
import unittest
from unittest import mock

import torch

spec = importlib.util.spec_from_file_location("trigger_gate_gate", pathlib.Path(__file__).parents[1] / "gate.py")
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


def make_gate(rows=(0,), tokens=("a",), **kwargs):
    return gate.Gate(trigger="a", text="a", rows=list(rows), tokens=list(tokens), pairs={}, **kwargs)


def run_with(gates, *steps, blur=1):
    """A Run after one update per step; a step maps a member's rows to its density."""
    run = gate.Run(gates)
    with mock.patch.object(gate, "BLUR", blur):
        for number, density in enumerate(steps):
            run.begin_call(1.0 - number / 10, (2, 2))
            with mock.patch.object(gate, "trigger_density",
                                   side_effect=lambda q, k, f, s, e, rows: torch.tensor([density[tuple(rows)]])):
                run.update(None, None, None, 0, 4)
    return run


class RowTests(unittest.TestCase):
    def test_a_trigger_split_across_tokens(self):
        pieces = ["the", " woman", " oh", "wx_", "an", "na", " smiles"]
        self.assertEqual(gate.rows_for_span(pieces, "ohwx_anna"), [2, 3, 4, 5])
        self.assertEqual(gate.rows_for_span(pieces, "woman"), [1])

    def test_a_trigger_not_in_the_prompt_raises(self):
        for pieces, trigger in ((["a", " man"], "ohwx"), (["a"], "")):
            with self.assertRaises(ValueError):
                gate.rows_for_span(pieces, trigger)

    def test_every_mention_of_a_phrase(self):
        pieces = ["a", " man", " in", " a", " cap", " waves", ",", " a", " man", " in", " a", " cap", " smiles"]
        self.assertEqual(gate.rows_for_all_spans(pieces, "a man in a cap"), [0, 1, 2, 3, 4, 7, 8, 9, 10, 11])
        self.assertEqual(gate.rows_for_all_spans(pieces, "a woman"), [])
        self.assertEqual(gate.rows_for_all_spans(pieces, ""), [])

    def test_others_become_members_and_late_rows_without_the_trigger(self):
        pieces = ["the", " woman", " oh", "wx", " and", " a", " bald", " man", ",", " a", " bald", " man"]
        members, late, missing = gate.other_members(pieces, "a bald man\na bald man\na unicorn\n", [2, 3])
        self.assertEqual(members, {"a bald man": ([5, 6, 7], [" a", " bald", " man"])})
        self.assertEqual(late, [5, 6, 7, 9, 10, 11])
        self.assertEqual(missing, ["a unicorn"])
        self.assertEqual(gate.other_members(pieces, "the woman ohwx", [2, 3])[1], [0, 1])

    def test_distinct_rows_drop_tokens_another_trigger_shares(self):
        members = {0: ([2, 3], ["ohwx", "_anna"]), 1: ([7, 8], ["ohwx", "_beth"])}
        self.assertEqual(gate.distinct_rows(members, 0), [3])
        self.assertEqual(gate.distinct_rows(members, 1), [8])

    def test_distinct_rows_keep_everything_when_nothing_is_left(self):
        self.assertEqual(gate.distinct_rows({0: ([2], ["x"]), 1: ([7], ["x"])}, 0), [2])


class DeltaTests(unittest.TestCase):
    def test_the_gate_scales_only_the_image_tokens_of_each_image(self):
        opening = torch.tensor([[0.0, 0.5, 1.0], [1.0, 1.0, 0.0]])
        delta = torch.ones(2, 5, 2)
        out = gate.gated_delta(delta, opening)
        self.assertEqual(out[..., 0].tolist(), [[1.0, 1.0, 0.0, 0.5, 1.0], [1.0, 1.0, 1.0, 1.0, 0.0]])
        self.assertTrue(torch.equal(delta, torch.ones(2, 5, 2)))

    def test_no_gate_or_no_image_tokens_means_the_full_change(self):
        delta = torch.ones(1, 2, 2)
        self.assertIs(gate.gated_delta(delta, None), delta)
        self.assertIs(gate.gated_delta(delta, torch.zeros(1, 3)), delta)

    def test_late_zeroes_only_the_listed_text_rows(self):
        delta = torch.ones(1, 5, 2)
        out = gate.late_delta(delta, [1, 4], tokens=2)  # 3 text rows; row 4 is an image token
        self.assertEqual(out[0, :, 0].tolist(), [1.0, 0.0, 1.0, 1.0, 1.0])
        self.assertTrue(torch.equal(delta, torch.ones(1, 5, 2)))
        self.assertIs(gate.late_delta(delta, [], tokens=2), delta)


class RunTests(unittest.TestCase):
    def test_a_token_keeps_its_highest_gate(self):
        run = run_with([make_gate()], {(0,): [2.0, 0.0, 1.0, 0.0]}, {(0,): [0.0, 2.0, 0.0, 0.0]})
        self.assertTrue(torch.allclose(run.states[0].opening, torch.tensor([[1.0, 1.0, 0.5, 0.0]])))

    def test_each_token_opens_only_the_gate_of_the_character_it_attends_to_most(self):
        run = run_with([make_gate([0], ["a"]), make_gate([1], ["b"])],
                       {(0,): [2.0, 1.0, 0.0, 1.4], (1,): [1.0, 2.0, 0.0, 1.4]})
        self.assertTrue(torch.allclose(run.states[0].opening, torch.tensor([[1.0, 0.0, 0.0, 1.0]])))
        self.assertTrue(torch.allclose(run.states[1].opening, torch.tensor([[0.0, 1.0, 0.0, 1.0]])))

    def test_another_person_shuts_the_gate_on_themselves(self):
        run = run_with([make_gate([0], ["a"], others={"a man": ([5], ["man"])})],
                       {(0,): [2.0, 1.5, 0.0, 0.0], (5,): [0.5, 3.0, 0.0, 0.0]})
        self.assertTrue(torch.allclose(run.states[0].opening, torch.tensor([[1.0, 0.0, 0.0, 0.0]])))

    def test_a_repeated_sigma_is_the_same_step(self):
        run = gate.Run([make_gate()])
        steps = []
        for sigma in (1.0, 0.5, 0.5, 0.2):
            run.begin_call(sigma, (2, 2))
            steps.append(run.step)
        self.assertEqual(steps, [0, 1, 1, 2])


class DensityTests(unittest.TestCase):
    def test_density_is_attention_on_the_rows_over_the_image_mean(self):
        torch.manual_seed(0)
        q, k = torch.randn(2, 4, 9, 8), torch.randn(2, 2, 9, 8)
        out = gate.trigger_density(q, k, None, 3, 9, [0, 2])
        attention = torch.softmax(q[:, :, 3:] @ k.repeat_interleave(2, dim=1).transpose(-1, -2) * 8 ** -0.5, dim=-1)
        mass = attention[..., [0, 2]].sum(-1).mean(1)
        self.assertTrue(torch.allclose(out, mass / mass.mean(1, keepdim=True), atol=1e-5))


if __name__ == "__main__":
    unittest.main()
