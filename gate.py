"""The gate: where in the picture a trigger's person is, read from Krea 2's own attention.

A LoRA's change is added through forward hooks instead of being merged, and each image token's
share of it is scaled by how much that token attends to the trigger's words in block 8, relative
to the rest of the picture. No ComfyUI imports at module level, so the tests run without it.

Within a step, blocks after MASK_BLOCK use that step's gate and the earlier ones the previous
step's, so the first step's early blocks run ungated.
"""
import dataclasses

import torch
import torch.nn.functional as F

MASK_BLOCK = 8
BLUR = 3
# Steps during which a LoRA leaves the other people's words alone: the layout is drawn by then.
LATE_STEP = 4
CHUNK = 256


@dataclasses.dataclass(eq=False)
class Gate:
    """One gated LoRA on a model. Never written to after it is built: ComfyUI caches the model
    that carries it, and several samplers can share it."""
    trigger: str
    text: str
    rows: list[int]
    tokens: list[str]
    pairs: dict[str, tuple]  # module name -> (down, up, scale), strength included in scale
    others: dict[str, tuple[list[int], list[str]]] = dataclasses.field(default_factory=dict)
    late_rows: list[int] = dataclasses.field(default_factory=list)
    lo: float = 0.6
    hi: float = 1.4


class GateState:
    """What one gate has learned so far in one sampling run."""

    def __init__(self, gate: Gate):
        self.gate = gate
        self.pairs = dict(gate.pairs)  # replaced by device copies as modules are reached
        self.peak = None               # each token's highest ramp so far
        self.opening = None            # (batch, image tokens), or None while ungated


class Run:
    """The gates of one model for one sampling run, competing with each other and with the other
    people their prompts describe. Dropped when sampling ends, and the LoRAs' device copies with it."""

    def __init__(self, gates):
        self.states = [GateState(gate) for gate in gates]
        self.members = {index: (gate.rows, gate.tokens) for index, gate in enumerate(gates)}
        for gate in gates:
            for phrase, member in gate.others.items():
                self.members[phrase] = member
        self.sigmas = []
        self.step = 0
        self.grid = (0, 0)
        self.freqs = {}
        self.mask_seen = False
        self.modules_seen = set()

    @property
    def tokens(self):
        return self.grid[0] * self.grid[1]

    def begin_call(self, sigma: float, grid: tuple[int, int]):
        """Prepares for one model call. A sampler that calls the model twice at one sigma is
        still on the same step."""
        if sigma not in self.sigmas:
            self.sigmas.append(sigma)
        self.step = self.sigmas.index(sigma)
        self.grid = grid
        self.freqs, self.mask_seen, self.modules_seen = {}, False, set()

    def update(self, q, k, freqs, start: int, end: int):
        """Reads every member's density from MASK_BLOCK's queries and keys, and sets each gate."""
        densities = {member: blurred(trigger_density(q, k, freqs, start, end, distinct_rows(self.members, member)),
                                     self.grid)
                     for member in self.members}
        best = torch.stack(list(densities.values())).amax(0)
        for index, state in enumerate(self.states):
            own = densities[index]
            opening = ramp(own, state.gate.lo, state.gate.hi)
            state.peak = opening if state.peak is None else torch.maximum(state.peak, opening)
            state.opening = state.peak * (own >= best)


# token rows

def rows_for_all_spans(pieces: list[str], span: str) -> list[int]:
    """The indexes of the decoded token pieces that spell every occurrence of `span` in their
    concatenation, including pieces it only partly covers."""
    joined, found, start = "".join(pieces), set(), 0
    while span and (start := joined.find(span, start)) >= 0:
        found.update(_rows_between(pieces, start, start + len(span)))
        start += len(span)
    return sorted(found)


def rows_for_span(pieces: list[str], span: str) -> list[int]:
    """The rows of the first occurrence of `span`."""
    joined = "".join(pieces)
    start = joined.find(span)
    if not span or start < 0:
        raise ValueError(f"{span!r} is not in the prompt. The trigger has to appear in `text` exactly as written.")
    return _rows_between(pieces, start, start + len(span))


def _rows_between(pieces, start, end):
    found, offset = [], 0
    for index, piece in enumerate(pieces):
        if offset < end and offset + len(piece) > start:
            found.append(index)
        offset += len(piece)
    return found


def other_members(pieces: list[str], others: str, trigger_rows: list[int]):
    """The people in `others` (one phrase per line) that the prompt spells: each one's
    (rows, tokens) at its first mention, the rows of every mention without the trigger's own,
    and the phrases the prompt does not spell."""
    members, late, missing = {}, set(), []
    for phrase in dict.fromkeys(line.strip() for line in others.splitlines() if line.strip()):
        every = rows_for_all_spans(pieces, phrase)
        if not every:
            missing.append(phrase)
            continue
        first = rows_for_span(pieces, phrase)
        members[phrase] = (first, [pieces[i] for i in first])
        late.update(every)
    return members, sorted(late - set(trigger_rows)), missing


def distinct_rows(members: dict, member) -> list[int]:
    """A member's rows without the tokens another member also has (the "ohwx" in both "ohwx_anna"
    and "ohwx_beth"); all of them if none is left."""
    rows, tokens = members[member]
    shared = {t.strip().lower() for other, (_, ts) in members.items() if other != member for t in ts}
    return [r for r, t in zip(rows, tokens) if t.strip().lower() not in shared] or rows


# the map

def trigger_density(q, k, freqs, start: int, end: int, rows: list[int]):
    """How much each image token attends to `rows`, averaged over heads, relative to the image's
    mean: (batch, image tokens)."""
    if freqs is not None:
        from comfy.ldm.flux.math import apply_rope
        q, k = apply_rope(q, k, freqs)
    if k.shape[1] != q.shape[1]:
        k = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
    index = torch.tensor(rows, device=q.device)
    scale = q.shape[-1] ** -0.5
    images = []
    for queries, keys in zip(q[:, :, start:end], k):
        keys, mass = keys.float(), []
        for c in range(0, queries.shape[1], CHUNK):
            scores = torch.einsum("hnd,hld->hnl", queries[:, c:c + CHUNK].float(), keys) * scale
            total = torch.logsumexp(scores, dim=-1, keepdim=True)
            mass.append(torch.exp(scores.index_select(-1, index) - total).sum(-1).mean(0))
        images.append(torch.cat(mass))
    mass = torch.stack(images)
    return mass / mass.mean(dim=1, keepdim=True).clamp(min=1e-12)


def blurred(density, grid: tuple[int, int]):
    maps = density.reshape(-1, 1, *grid)
    return F.avg_pool2d(maps, BLUR, stride=1, padding=BLUR // 2, count_include_pad=False).flatten(1)


def ramp(density, lo: float, hi: float):
    return ((density - lo) / (hi - lo)).clamp(0, 1)


# the LoRA's change

def gated_delta(delta, opening):
    """`delta` with its image tokens (the last ones of the sequence) scaled by their gate. The
    text before them gets the full change."""
    if opening is None or delta.dim() != 3 or delta.shape[1] < opening.shape[1]:
        return delta
    image = delta.shape[1] - opening.shape[1]
    delta = delta.clone()
    delta[:, image:] *= opening.to(delta.device, delta.dtype)[..., None]
    return delta


def late_delta(delta, rows: list[int], tokens: int):
    """`delta` with the text rows in `rows` zeroed. The text is everything before the last
    `tokens` image tokens."""
    kept = [r for r in rows if r < delta.shape[1] - tokens] if delta.dim() == 3 else []
    if not kept:
        return delta
    delta = delta.clone()
    delta[:, kept] = 0
    return delta


# hooks

def _freqs_hook(run: Run):
    def hook(module, args, output):
        run.freqs[int(output.shape[2])] = output
    return hook


def _mask_hook(run: Run):
    def hook(module, args, output):
        # A guidance pack such as krea2-nag runs a negative sequence through the same module
        # after the positive one. Only the first is the picture's prompt.
        if run.mask_seen:
            return
        run.mask_seen = True
        q, k = output
        length = int(q.shape[2])
        with torch.no_grad():
            run.update(q, k, run.freqs.get(length), length - run.tokens, length)
    return hook


def _lora_hook(run: Run, name: str, states: list[GateState]):
    """Adds every gated LoRA's change to one module, from the module's own input."""
    def hook(module, args, output):
        x = args[0]
        positive = name not in run.modules_seen
        run.modules_seen.add(name)
        total = output
        for state in states:
            down, up, scale = state.pairs[name]
            if down.dtype != x.dtype or down.device != x.device:
                down, up = down.to(x.device, x.dtype), up.to(x.device, x.dtype)
                state.pairs[name] = (down, up, scale)
            delta = (x @ down.T) @ up.T
            if positive and run.step < LATE_STEP:
                delta = late_delta(delta, state.gate.late_rows, run.tokens)
            total = total + gated_delta(delta, state.opening) * scale
        return total
    return hook


def attach(model, run: Run) -> list:
    """Registers the hooks for one call of Krea 2's diffusion model and returns their handles."""
    by_module = {}
    for state in run.states:
        for name in state.pairs:
            by_module.setdefault(name, []).append(state)
    handles = []
    try:
        for name, states in by_module.items():
            handles.append(model.get_submodule(name).register_forward_hook(_lora_hook(run, name, states)))
        handles.append(model.pe_embedder.register_forward_hook(_freqs_hook(run)))
        handles.append(model.blocks[MASK_BLOCK].attn.qknorm.register_forward_hook(_mask_hook(run)))
    except Exception:
        for handle in handles:
            handle.remove()
        raise
    return handles
