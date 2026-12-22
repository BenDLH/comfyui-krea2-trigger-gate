"""The nodes in ComfyUI's own sampler, on a toy-sized Krea 2 with random weights, on the CPU.

    COMFYUI_PATH=/path/to/ComfyUI python -m unittest discover tests
"""
import importlib.util
import os
import pathlib
import sys
import types
import unittest
from unittest import mock

import torch

COMFYUI = os.environ.get("COMFYUI_PATH")
ROOT = pathlib.Path(__file__).parents[1]
TXT, LAYERS, FEATURES, BLOCKS = 16, 12, 64, 10
PROMPT = "ohwx_anna hugs ohwx_beth beside a man"
WORDS = ["ohwx", "_anna", " hugs", " ohwx", "_beth", " beside", " a", " man"]
TEMPLATE = 3  # tokens the encoder drops from the front

if COMFYUI:
    argv, sys.argv = sys.argv, ["test", "--cpu"]
    sys.path.insert(0, COMFYUI)
    import comfy.options
    comfy.options.enable_args_parsing()
    import comfy.model_base
    import comfy.model_patcher
    import comfy.sample
    import comfy.sd
    import comfy.supported_models
    sys.argv = argv

    pack = types.ModuleType("trigger_gate_pack")
    pack.__path__ = [str(ROOT)]
    sys.modules["trigger_gate_pack"] = pack
    spec = importlib.util.spec_from_file_location("trigger_gate_pack.nodes", ROOT / "nodes.py")
    nodes = importlib.util.module_from_spec(spec)
    sys.modules["trigger_gate_pack.nodes"] = nodes
    spec.loader.exec_module(nodes)


class Clip:
    """The parts of ComfyUI's CLIP the node uses, with one token per entry of WORDS."""
    tokenizer = types.SimpleNamespace(qwen3vl_4b=types.SimpleNamespace(tokenizer=types.SimpleNamespace(
        decode=lambda ids: WORDS[ids[0] - TEMPLATE])))

    def tokenize(self, text):
        return {"qwen3vl_4b": [[(i, 1.0) for i in range(TEMPLATE + len(WORDS))]]}

    def encode_from_tokens(self, tokens):
        return torch.zeros(1, len(WORDS), 4)


def toy_model():
    config = comfy.supported_models.Krea2({
        "image_model": "krea2", "features": FEATURES, "tdim": 32, "txtdim": TXT, "heads": 4, "kvheads": 2,
        "multiplier": 2, "layers": BLOCKS, "txtlayers": LAYERS, "txtheads": 2, "txtkvheads": 2})
    config.set_inference_dtype(torch.float32, None)
    model = comfy.model_base.Krea2(config, device="cpu")
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for parameter in model.diffusion_model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.15)
    return comfy.model_patcher.ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))


def lora_file(seed, names=("diffusion_model.blocks.{}.attn.wq", "diffusion_model.blocks.{}.attn.wo"), rank=4):
    generator, file = torch.Generator().manual_seed(seed), {}
    for block in range(BLOCKS):
        for name in names:
            key = name.format(block)
            file[f"{key}.lora_A.weight"] = torch.randn(rank, FEATURES, generator=generator) * 0.3
            file[f"{key}.lora_B.weight"] = torch.randn(FEATURES, rank, generator=generator) * 0.3
            file[f"{key}.alpha"] = torch.tensor(2.0)
    return file


@unittest.skipUnless(COMFYUI, "set COMFYUI_PATH to run against ComfyUI")
class SamplerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = toy_model()
        generator = torch.Generator().manual_seed(1)
        cls.positive = [[torch.randn(1, len(WORDS), LAYERS * TXT, generator=generator), {}]]
        cls.negative = [[torch.randn(1, len(WORDS), LAYERS * TXT, generator=generator), {}]]
        cls.files = {"anna": lora_file(1), "beth": lora_file(2)}

    def gated(self, model=None, trigger="ohwx_anna", lora="anna", text=PROMPT, file=None, **inputs):
        file = self.files[lora] if file is None else file
        with mock.patch.object(nodes.folder_paths, "get_full_path_or_raise", return_value=lora), \
                mock.patch.object(nodes.comfy.utils, "load_torch_file", return_value=file), \
                mock.patch("builtins.print"):
            return nodes.Krea2TriggerGatedLora().apply(model or self.model, Clip(), text, trigger, lora, 0.8, **inputs)[0]

    def sample(self, model, seeds=(5,), cfg=1.0, positive=None, sampler="euler"):
        noise = torch.cat([torch.randn(1, 16, 1, 12, 8, generator=torch.Generator().manual_seed(s)) for s in seeds])
        with torch.no_grad():
            return comfy.sample.sample(model, noise, 4, cfg, sampler, "simple", positive or self.positive, self.negative,
                                       torch.zeros_like(noise), disable_pbar=True, seed=seeds[0])

    def assertSame(self, a, b, atol=1e-4):
        self.assertTrue(torch.allclose(a, b, atol=atol), f"differ by up to {(a - b).abs().max():.2g}")

    def assertDifferent(self, a, b):
        self.assertGreater((a - b).abs().max(), 1e-2)

    def test_a_fully_open_gate_is_the_merged_lora(self):
        merged, _ = comfy.sd.load_lora_for_models(self.model, None, self.files["anna"], 0.8, 0)
        merged = self.sample(merged)
        self.assertSame(self.sample(self.gated(low=-2.0, high=-1.0)), merged)
        self.assertDifferent(self.sample(self.gated()), merged)
        self.assertDifferent(self.sample(self.model), merged)

    def test_the_same_model_samples_the_same_twice(self):
        model = self.gated(others="a man")
        first = self.sample(model)
        self.sample(model, seeds=(6,))
        self.assertSame(self.sample(model), first, atol=0)

    def test_a_changed_second_node_leaves_the_cached_first_one_working(self):
        first = self.gated()
        before = self.sample(self.gated(first, "ohwx_beth", "beth"))
        self.sample(self.gated(first, "ohwx_beth", "beth", low=0.2))
        self.assertSame(self.sample(self.gated(first, "ohwx_beth", "beth")), before, atol=0)
        self.assertSame(self.sample(first), self.sample(self.gated()), atol=0)

    def test_a_batch_gates_each_image_by_itself(self):
        model = self.gated(others="a man")
        batch = self.sample(model, seeds=(5, 6))
        self.assertSame(batch[:1], self.sample(model, seeds=(5,)))
        self.assertSame(batch[1:], self.sample(model, seeds=(6,)))

    def test_the_order_of_two_characters_does_not_matter(self):
        one = self.gated(self.gated(), "ohwx_beth", "beth")
        two = self.gated(self.gated(None, "ohwx_beth", "beth"), "ohwx_anna", "anna")
        self.assertSame(self.sample(one), self.sample(two))

    def test_nothing_is_left_on_the_model(self):
        model = self.gated()
        self.sample(model, sampler="heun")
        self.assertNotIn(nodes.RUN_KEY, model.model_options["transformer_options"])
        self.assertEqual(sum(len(m._forward_hooks) for m in model.model.diffusion_model.modules()), 0)
        self.assertNotIn(nodes.KEY, self.model.model_options.get("transformer_options", {}))

    def test_an_error_while_sampling_leaves_no_hooks(self):
        model = self.gated()
        with mock.patch.object(nodes.Run, "update", side_effect=RuntimeError("stop")):
            with self.assertRaisesRegex(RuntimeError, "stop"):
                self.sample(model)
        self.assertEqual(sum(len(m._forward_hooks) for m in model.model.diffusion_model.modules()), 0)
        self.assertSame(self.sample(model), self.sample(self.gated()), atol=0)

    def test_cfg_and_reference_images_are_refused(self):
        with self.assertRaisesRegex(RuntimeError, "CFG 1"):
            self.sample(self.gated(), cfg=3.0)
        reference = [[self.positive[0][0], {"reference_latents": [torch.zeros(1, 16, 1, 12, 8)]}]]
        with self.assertRaisesRegex(RuntimeError, "reference images"):
            self.sample(self.gated(), positive=reference)

    def test_diffusers_keys_give_the_same_lora(self):
        renamed = {key.replace("diffusion_model.blocks", "transformer.transformer_blocks").replace("attn.wq", "attn.to_q")
                   .replace("attn.wo", "attn.to_out.0"): value for key, value in self.files["anna"].items()}
        self.assertSame(self.sample(self.gated(file=renamed)), self.sample(self.gated()), atol=0)

    def test_text_side_weights_are_merged(self):
        text_side = lora_file(3, names=("diffusion_model.txtmlp.3",))
        text_side = {k: v for k, v in text_side.items() if ".txtmlp." in k}
        model = self.gated(file={**self.files["anna"], **text_side})
        self.assertEqual(list(model.patches), ["diffusion_model.txtmlp.3.weight"])

    def test_unusable_files_and_prompts_are_refused(self):
        dora = {**self.files["anna"], "diffusion_model.blocks.0.attn.wq.dora_scale": torch.ones(1, FEATURES)}
        with self.assertRaisesRegex(ValueError, "plain LoRA"):
            self.gated(file=dora)
        with self.assertRaisesRegex(ValueError, "Is it a Krea 2 LoRA"):
            self.gated(file={"other.lora_A.weight": torch.ones(1, 1)})
        with self.assertRaisesRegex(ValueError, "not in the prompt"):
            self.gated(trigger="ohwx_carla")
        with self.assertRaisesRegex(ValueError, "same `text`"):
            self.gated(self.gated(), "ohwx_beth", "beth", text="another prompt")


if __name__ == "__main__":
    unittest.main()
