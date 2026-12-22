# Krea 2 Trigger Gate

ComfyUI nodes that apply a Krea 2 character LoRA only where the picture shows that character.
Everyone else in the image keeps their own face, and two or three characters fit in one image from
the prompt alone. There are no masks or boxes to draw, no second pass, and nothing to retrain.

A character LoRA normally changes the whole picture, so strangers start to look like your
character, and two stacked character LoRAs blend into one person. This node reads from the model's
own attention where the trigger word's person is, at every step, and adds the LoRA's change there.

Two characters among friends. A has black curls, B an auburn bob:

| LoRAs in normal loaders | gated |
|---|---|
| ![Four friends on a rooftop. A has turned into a second B, and the woman with pink hair has B's bob](images/two_characters_normal.jpg) | ![The same prompt and seed. A and B are themselves, and so are their friends](images/two_characters_gated.jpg) |

One character, B on the far left, among coworkers:

| LoRA in a normal loader | gated |
|---|---|
| ![Five coworkers. The woman in the middle is a second B](images/one_character_normal.jpg) | ![The same prompt and seed. Only the woman on the far left is B](images/one_character_gated.jpg) |

Each pair uses the same prompt and seed, with the other people typed into `others`. These were picked
because the difference is easy to see. The tables below count every image, including the failures.

## How it works

1. **Find the person.** From the first step, the image tokens that make up a character attend to
   the character's trigger word several times more than the rest of the picture does. In Krea 2's
   block 8 that attention outlines the whole figure.
2. **Gate the LoRA.** The LoRA's change to the transformer blocks is added while sampling instead
   of being merged into the weights. For each image token it is scaled from 0 to 1 by that
   attention, and a token keeps the highest gate it has reached.
3. **Let the characters compete.** With several gated LoRAs on a model, each image token opens only
   the gate of the character it attends to most. People without a LoRA can compete too: name them
   in `others`, and the LoRAs stay off them.

The words of the prompt still get the LoRA's full change, except the words for the people in
`others`, which are left alone for the first 4 steps.

## Results

Krea 2 Turbo fp8, 8 steps, CFG 1. Faces are matched with SFace against each character's reference
faces. A face "reads as" a character above the 99th percentile of unrelated faces. "Likeness" is
the character's own median match.

One photoreal character among other people, 10 prompts x 3 seeds each:

| | character present | likeness | other faces that read as the character |
|---|---|---|---|
| A, normal LoRA | 30/30 | 0.70 | 32/56 (57%) |
| A, gated | 28/30 | 0.68 | 12/61 (20%) |
| A, gated, with `others` | 28/30 | 0.67 | 10/59 (17%) |
| B, normal LoRA | 27/30 | 0.67 | 15/51 (29%) |
| B, gated | 26/30 | 0.67 | 3/53 (6%) |
| B, gated, with `others` | 26/30 | 0.67 | 2/57 (4%) |

Several characters in one image, with `others`. "Everyone is themselves" means that each character's
face reads as that character and as none of the others:

| | everyone is themselves | characters' faces that also read as another character |
|---|---|---|
| A + B, LoRAs stacked | 1/24 | 24/48 |
| A + B, gated | 18/24 | 3/48 |
| three stylised characters, LoRAs stacked | 0/8 | 0/24 (all three blend into one new face) |
| three stylised characters, gated | 6/8 | 0/24 |

The three-character count is a close call: it moves between 5 and 7 of 8 with the choice of reference faces.

The `others` phrases in these tests were written by hand, and the tests ran before the node began
leaving those phrases alone for the first 4 steps. The pictures at the top are from this version. A gated image takes about 25% longer
(12.3 s against 9.8 s on an RTX 4090).

## Install

Clone this repository into `ComfyUI/custom_nodes`:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/BenDLH/comfyui-krea2-trigger-gate
```

It has no Python dependencies of its own. Tested with ComfyUI 0.46.4.

## Use

Open `example_workflows/krea2_trigger_gate.json` for one character, or
`example_workflows/krea2_trigger_gate_two_characters.json` for two.

**Krea 2 Trigger-Gated LoRA** takes the place of the LoRA loader. Use one per character, chained.
Style LoRAs stay in their normal loaders.

| input | what it does |
|---|---|
| `model`, `clip` | Krea 2 Turbo and its text encoder |
| `text` | your positive prompt, exactly as it is encoded: wire one text node to this and to CLIPTextEncode |
| `trigger` | the character's trigger word, spelled as in the prompt |
| `lora_name`, `strength` | as on a LoRA loader |
| `others` | optional: the other people in the prompt, one phrase per line, copied from it word for word |
| `low`, `high` | advanced: attention to the trigger, relative to the picture's average, where the LoRA starts to apply (0.6) and applies in full (1.4) |

**Krea 2 Find Other People** can fill in `others`. It asks Krea 2's own text encoder, a language
model that is already loaded, who else is in the prompt. That takes a second or two per prompt, and
the prompt doesn't leave your machine.

Tips:

- **Say what the character is, right before the trigger:** "the woman ohwx_anna in a black dress".
  If the prompt never says so, people outside the LoRA's usual look can appear in the character's place.
- **Give characters distinct triggers.** Parts two triggers share (the "ohwx" in "ohwx_anna" and
  "ohwx_beth") are ignored when they compete.
- **Describe the other people** in a few words ("a bearded man in a cap"). A described person holds
  their own look better than "a friend".

## Limits

- **Krea 2 Turbo at CFG 1 only.** Higher CFG is refused with an error, and so are reference images.
- **Plain LoRA files only**, in any key format ComfyUI reads. LoKr, LoHa and DoRA are refused.
- **It costs a little likeness,** 0.02 or less for the photoreal characters above and about 0.04 for
  stylised ones.
- **Touching faces are the hard case.** Where two faces meet, the gates can split a face between them.
- **It doesn't remove everything.** A little of the character still reaches other people through the
  words of the prompt, which are not gated.
- **Finding other people is hit and miss.** On 92 labelled prompts it found 45 of the 54 other people,
  with 2 wrong phrases, and listed nobody in the 46 prompts where nobody else was there. It was tuned
  on those prompts, so expect less on yours: on the last 24, before the final fixes, it found 5 of 13.
  Crowds and groups are what it misses most. A person it misses is treated as if `others` were empty.
  Check the console for what it found, or type the phrases yourself.
- Each gated LoRA keeps a copy of its weights on the GPU while it samples, about 200 MB for a rank 32 file.
- Each sampler starts its gates from scratch, so a second pass or a split schedule runs its first
  blocks ungated.

It works with [ComfyUI-Krea2-NAG](https://github.com/iljung1106/ComfyUI-Krea2-NAG), in either order.

## Related work

[FreeFuse](https://arxiv.org/abs/2510.23515) also derives subject masks for several LoRAs from the
model's attention, without training. It builds its masks at one step and then holds them. This node
updates the gate at every step, works for a single character among strangers, and lets people without
a LoRA compete.

## Tests

```bash
python -m unittest discover tests
```

The tests in `test_comfy.py` run the nodes in ComfyUI's own sampler on a toy-sized Krea 2, on the
CPU. Set `COMFYUI_PATH` to a ComfyUI folder to include them.

## Licence

Apache-2.0
