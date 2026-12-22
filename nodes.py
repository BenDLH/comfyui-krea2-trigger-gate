"""Krea 2 character LoRAs applied only where their trigger's person is.

The gates travel on the model, in its transformer options. What they learn while sampling lives in
a `Run` made when a sampler starts and dropped when it ends, so nothing carries over between seeds,
samplers or prompts, whatever ComfyUI has cached.
"""
import torch

import comfy.lora
import comfy.lora_convert
import comfy.model_base
import comfy.utils
import comfy.weight_adapter
import folder_paths
from comfy.patcher_extension import WrappersMP

from .gate import Gate, Run, attach, other_members, rows_for_span
from .people import find_others, split_triggers

LOG = "[krea2-trigger-gate]"
KEY = "krea2_trigger_gate"
RUN_KEY = "krea2_trigger_gate_run"
BLOCKS = "diffusion_model.blocks."


def prompt_pieces(clip, text):
    """The decoded token behind each conditioning row of `text`."""
    tokens = clip.tokenize(text)
    if "qwen3vl_4b" not in tokens:
        raise ValueError("The trigger gate needs Krea 2's text encoder (CLIPLoader, type krea2).")
    ids = [int(pair[0]) for pair in tokens["qwen3vl_4b"][0]]
    # The encoder drops the template in front of the prompt, so the rows are the last tokens.
    rows = clip.encode_from_tokens(tokens).shape[1]
    tokenizer = clip.tokenizer.qwen3vl_4b.tokenizer
    return [tokenizer.decode([i]) for i in ids[len(ids) - rows:]]


def split_lora(weights, base_model, name, strength):
    """The LoRA's change to the transformer blocks as (down, up, scale) per module, and every other
    patch for ComfyUI to merge. ComfyUI's loader reads the file, so any key format it knows works."""
    key_map = comfy.lora.model_lora_keys_unet(base_model, {})
    loaded = comfy.lora.load_lora(comfy.lora_convert.convert_lora(weights), key_map)
    pairs, rest = {}, {}
    for key, patch in loaded.items():
        if not (isinstance(key, str) and key.startswith(BLOCKS)):
            rest[key] = patch
            continue
        if not isinstance(patch, comfy.weight_adapter.LoRAAdapter) or any(w is not None for w in patch.weights[3:]):
            raise ValueError(f"{name}: only plain LoRA weights can be gated, and {key} is not one "
                             "(LoKr, LoHa, DoRA and full-weight files are not supported).")
        up, down, alpha = patch.weights[:3]
        module = key.removeprefix("diffusion_model.").removesuffix(".weight")
        pairs[module] = (down, up, strength * (alpha / down.shape[0] if alpha is not None else 1.0))
    if not pairs:
        raise ValueError(f"{name} changes none of Krea 2's transformer blocks. Is it a Krea 2 LoRA?")
    return pairs, rest


def sample_wrapper(executor, *args, **kwargs):
    # The guider's model options are its own copy for this run (CFGGuider.sample).
    options = executor.class_obj.model_options["transformer_options"]
    options[RUN_KEY] = Run(options[KEY])
    try:
        return executor(*args, **kwargs)
    finally:
        del options[RUN_KEY]


def transformer_options_of(args, kwargs):
    if "transformer_options" in kwargs:
        return kwargs["transformer_options"]
    return args[-1] if args and isinstance(args[-1], dict) else {}


def has_reference_latents(args, kwargs):
    # Passed by position, before transformer_options, or by name, depending on ComfyUI's version.
    return bool(kwargs.get("ref_latents")) or any(isinstance(a, (list, tuple)) and len(a) > 0 for a in args)


def model_wrapper(executor, x, timesteps, context, *args, **kwargs):
    options = transformer_options_of(args, kwargs)
    run = options.get(RUN_KEY)
    if run is None:
        raise RuntimeError("The trigger gate only works with samplers that go through ComfyUI's own sampling.")
    if options.get("cond_or_uncond", [0]) != [0]:
        raise RuntimeError("The trigger gate needs CFG 1 and a single positive prompt (Krea 2 Turbo).")
    if has_reference_latents(args, kwargs):
        raise RuntimeError("The trigger gate does not work with reference images.")
    sigma = options.get("sigmas", timesteps)
    model = executor.class_obj
    grid = tuple((side + model.patch - 1) // model.patch for side in x.shape[-2:])
    run.begin_call(float(torch.as_tensor(sigma).flatten()[0]), grid)
    handles = attach(model, run)
    try:
        return executor(x, timesteps, context, *args, **kwargs)
    finally:
        for handle in handles:
            handle.remove()


def add_gate(model, gate):
    """A clone of `model` with one more gate on it."""
    patched = model.clone()
    options = patched.model_options.setdefault("transformer_options", {})
    gates = options.get(KEY, ())
    if gates and gates[0].text != gate.text:
        raise ValueError("Every trigger-gated LoRA on a model needs the same `text`: the prompt you encode.")
    options[KEY] = (*gates, gate)
    if not gates:
        patched.add_wrapper_with_key(WrappersMP.OUTER_SAMPLE, KEY, sample_wrapper)
        patched.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, KEY, model_wrapper)
        # Outermost: a pack that replaces the model's forward (krea2-nag) never calls the wrappers
        # behind it, and the LoRA would silently do nothing.
        wrappers = patched.wrappers[WrappersMP.DIFFUSION_MODEL]
        patched.wrappers[WrappersMP.DIFFUSION_MODEL] = {KEY: wrappers.pop(KEY), **wrappers}
    return patched


class Krea2TriggerGatedLora:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "Krea 2 Turbo. Chain one of these nodes per character."}),
                "clip": ("CLIP", {"tooltip": "The text encoder that encodes your prompt."}),
                "text": ("STRING", {"multiline": True, "default": "", "tooltip":
                         "Your positive prompt, exactly as it is encoded. Wire one text node to both."}),
                "trigger": ("STRING", {"default": "", "tooltip":
                            "The LoRA's trigger word, spelled as in the prompt."}),
                "lora_name": (folder_paths.get_filename_list("loras"),),
                "strength": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.05}),
            },
            "optional": {
                "others": ("STRING", {"multiline": True, "default": "", "tooltip":
                           "The other people in the prompt, one phrase per line, copied from it word for word. "
                           "Each keeps the LoRA off that person. Krea 2 Find Other People can fill this in."}),
                "low": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 10.0, "step": 0.05, "advanced": True, "tooltip":
                        "Attention to the trigger, relative to the picture's average, at which the LoRA starts "
                        "to apply. Lower covers more of the character, and more of everyone else."}),
                "high": ("FLOAT", {"default": 1.4, "min": 0.05, "max": 10.0, "step": 0.05, "advanced": True,
                                   "tooltip": "Attention at which the LoRA applies in full."}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "loaders/krea2"
    DESCRIPTION = "Applies a Krea 2 character LoRA only where the picture shows the trigger's person."

    def apply(self, model, clip, text, trigger, lora_name, strength, others="", low=0.6, high=1.4):
        if not isinstance(model.model, comfy.model_base.Krea2):
            raise ValueError("The trigger gate only works with Krea 2 models.")
        if high <= low:
            raise ValueError("`high` must be above `low`.")
        trigger = trigger.strip()
        pieces = prompt_pieces(clip, text)
        rows = rows_for_span(pieces, trigger)
        people, late_rows, missing = other_members(pieces, others or "", rows)
        for phrase in missing:
            print(f"{LOG} {phrase!r} is not in the prompt word for word, ignored", flush=True)
        path = folder_paths.get_full_path_or_raise("loras", lora_name)
        weights = comfy.utils.load_torch_file(path, safe_load=True)
        pairs, rest = split_lora(weights, model.model, lora_name, strength)
        patched = add_gate(model, Gate(trigger=trigger, text=text, rows=rows, tokens=[pieces[i] for i in rows],
                                       pairs=pairs, others=people, late_rows=late_rows, lo=low, hi=high))
        if rest:
            patched.add_patches(rest, strength)
        print(f"{LOG} {lora_name} gated on {trigger!r}: {len(pairs)} modules, {len(rest)} merged, "
              f"kept off {list(people) or 'nobody in particular'}", flush=True)
        return (patched,)


class Krea2FindOtherPeople:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP", {"tooltip": "Krea 2's text encoder. It is a language model, and reads the prompt."}),
                "text": ("STRING", {"multiline": True, "default": "", "tooltip": "Your positive prompt."}),
                "triggers": ("STRING", {"default": "", "tooltip":
                             "Every character's trigger word in the prompt, separated by commas."}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("others",)
    FUNCTION = "find"
    CATEGORY = "loaders/krea2"
    DESCRIPTION = "Lists the people in a prompt who have no trigger word, for Krea 2 Trigger-Gated LoRA's `others`."

    def find(self, clip, text, triggers):
        names, found = split_triggers(triggers), []
        if names and text.strip():
            try:
                found = find_others(clip, text, names)
                print(f"{LOG} other people: {found}", flush=True)
            except Exception as error:  # the gate still works without them
                print(f"{LOG} could not look for other people: {error!r}", flush=True)
        return {"ui": {"gate_others": found}, "result": ("\n".join(found),)}


NODE_CLASS_MAPPINGS = {
    "Krea2TriggerGatedLora": Krea2TriggerGatedLora,
    "Krea2FindOtherPeople": Krea2FindOtherPeople,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Krea2TriggerGatedLora": "Krea 2 Trigger-Gated LoRA",
    "Krea2FindOtherPeople": "Krea 2 Find Other People",
}
