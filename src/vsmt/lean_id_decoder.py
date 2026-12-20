"""D-224-REV part F: an attention ID decoder after MOTIP as the association and birth cost.

MOTIP (Gao et al., CVPR 2025, "Multiple Object Tracking as ID Prediction") gives every current detection one
label of a dictionary of K ID words plus a newborn word.  A transformer decoder reads the current detections as
queries and the past observations of every trajectory, each concatenated with its trajectory's ID word, as keys.
This module is an unofficial adaptation written from the paper's description; no upstream code, class name or
configuration file is used.  It changes only who scores the sealed stage-A rows:

1. Query token of fragment f: a linear map (after a row LayerNorm) of [frozen descriptor of the front end, the
   vector the cosines of stage A use; centroid in the camera's yaw frame; AABB extents; log pixel count;
   depth-valid ratio] to ``TOKEN_DIM``, concatenated with the newborn word.
2. Trajectory tokens of each entity of the frame's recall union: the observations behind its last
   ``TRAJECTORY_LENGTH`` evidence items (the memory's own evidence list, so BIND, REACTIVATE, BIRTH, the dedup fold
   and the frame roll-back are followed without a second record), mapped by the same linear map with the centroid
   taken relative to the current camera, plus a learned embedding of the entity's state, concatenated with the ID
   word of the label the entity receives in this frame.  One learned null key per frame is always visible, so a
   frame whose recall is empty still has a key.
3. ``LAYERS`` post-norm layers at ``MODEL_DIM``: self-attention among the frame's fragments from the second layer
   on, cross-attention to the trajectory tokens in every layer with a learned bias per layer and head indexed by
   the frame gap of each token in ``GAP_BUCKETS`` log2 buckets, and a GELU feed-forward of ``FFN_DIM``.
4. A linear classifier over the K labels and the newborn word.  For fragment f the softmax runs over the labels of
   the entities paired with f in the sealed stage-A rows and the newborn word only; the association logit of
   (f, e) is log p(label(e) | f) and the birth logit is log p(newborn | f).  The frozen ``solve_frame`` takes
   cost = -logit, and the per-row normaliser cannot change the solve, so recall, candidates, solve, compile and
   executor stay Rb-ERI's.

Labels: at inference the recall union in entity-id order gets labels 0..N-1; in training a random permutation of
the K labels, as MOTIP trains.  Training augmentations at MOTIP's published rates: each trajectory token except an
entity's most recent one is dropped with probability ``OCCLUSION_PROBABILITY`` (the most recent one is kept so the
teacher target stays reachable), and at every past tick that holds tokens of two or more entities two of them
exchange their ID words with probability ``SWITCH_PROBABILITY``.

``run_frame`` wraps the frozen ``lean_runner.run_frame``: cell ``IDDec-AssocOnly`` runs the frozen AssocOnly path
(BIND and BIRTH, no existence step), cell ``IDDec-Lifecycle`` the frozen Rb-ERI path (existence MLP at ``tau_r``,
REACTIVATE).  The observation store it keeps beside the runner state holds only what the memory's evidence names.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from vsmt import lean_assignment as la
from vsmt import lean_memory as lm
from vsmt import lean_runner as lr

TRAJECTORY_LENGTH = 30
TOKEN_DIM = 256
ID_DIM = 256
MODEL_DIM = TOKEN_DIM + ID_DIM
LAYERS = 6
HEADS = 16
FFN_DIM = 1024
GAP_BUCKETS = 16
OCCLUSION_PROBABILITY = 0.5
SWITCH_PROBABILITY = 0.5
#: The two cells of part F and the frozen runner path each one takes.
CELLS: dict[str, str] = {"IDDec-AssocOnly": "AssocOnly", "IDDec-Lifecycle": "VSMT-lean"}
#: Observation fields after the descriptor: camera-frame centroid (3), AABB extents (3), log pixel count, depth ratio.
GEOMETRY_WIDTH = 8
UP = la.UP_AXIS_INDEX


class IDDecoderError(ValueError):
    pass


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise IDDecoderError(code)


# --------------------------------------------------------------------------
# 1. observations, the store and the frame inputs (numpy, no model)
# --------------------------------------------------------------------------

def observation_key(frame_digest: str, fragment_id: str) -> str:
    return f"{frame_digest}|{fragment_id}"


def observation(fragment: Mapping[str, Any], *, tick: int) -> dict[str, Any]:
    """What one fragment of the view contributes to a trajectory: public fields only."""

    lower = np.asarray(fragment["aabb_min_m"], dtype=np.float64)
    upper = np.asarray(fragment["aabb_max_m"], dtype=np.float64)
    return {"tick": int(tick), "descriptor": [float(v) for v in fragment["descriptor"]],
            "centroid_m": [float(v) for v in fragment["centroid_m"]], "extent_m": [float(v) for v in upper - lower],
            "log_pixels": math.log(float(fragment["pixel_count"])), "depth_valid_ratio": float(fragment["depth_valid_ratio"])}


def store_frame(store: Mapping[str, Any], view: Mapping[str, Any]) -> dict[str, Any]:
    """The store with this frame's fragments added (a new dict; the old one is not changed)."""

    out = dict(store)
    for fragment in view["fragments"]:
        out[observation_key(str(view["frame_digest"]), str(fragment["fragment_id"]))] = observation(fragment, tick=int(view["tick"]))
    return out


def trajectory_keys(entity: Mapping[str, Any], *, length: int = TRAJECTORY_LENGTH) -> list[str]:
    evidence = sorted(entity["evidence"], key=lambda item: (int(item["tick"]), str(item["fragment_id"])))
    return [observation_key(str(item["frame_digest"]), str(item["fragment_id"])) for item in evidence[-length:]]


def prune_store(store: Mapping[str, Any], memory: Mapping[str, Any], *, length: int = TRAJECTORY_LENGTH) -> dict[str, Any]:
    """Keep the observations the last ``length`` evidence items of some entity name; every one must be present."""

    keep: set[str] = set()
    for entity in memory["entities"]:
        keep.update(trajectory_keys(entity, length=length))
    missing = sorted(keep - set(store))
    _require(not missing, "trajectory_observation_missing_from_store")
    return {key: store[key] for key in sorted(keep)}


def yaw_frame(points: np.ndarray, camera_position: Sequence[float], camera_forward: Sequence[float]) -> np.ndarray:
    """World points to (right, up, forward) of the camera's heading; pitch is ignored, y is up."""

    forward = np.asarray(camera_forward, dtype=np.float64).copy()
    forward[UP] = 0.0
    norm = float(np.linalg.norm(forward))
    _require(norm > 1e-9, "camera_forward_is_vertical")
    forward /= norm
    horizontal = [axis for axis in range(3) if axis != UP]
    right = np.zeros(3)
    right[horizontal[0]], right[horizontal[1]] = forward[horizontal[1]], -forward[horizontal[0]]
    offset = np.asarray(points, dtype=np.float64).reshape(-1, 3) - np.asarray(camera_position, dtype=np.float64)
    return np.stack([offset @ right, offset[:, UP], offset @ forward], axis=1)


def observation_rows(items: Sequence[Mapping[str, Any]], view: Mapping[str, Any]) -> np.ndarray:
    """Token inputs: descriptor followed by the ``GEOMETRY_WIDTH`` geometry fields, relative to this frame's camera."""

    if not items:
        return np.zeros((0, 0), dtype=np.float32)
    centroids = yaw_frame(np.asarray([o["centroid_m"] for o in items]), view["camera_position_m"], view["camera_forward"])
    rows = [[*o["descriptor"], *c, *o["extent_m"], o["log_pixels"], o["depth_valid_ratio"]] for o, c in zip(items, centroids)]
    return np.asarray(rows, dtype=np.float32)


def gap_bucket(gap: int) -> int:
    _require(int(gap) >= 1, "trajectory_gap_not_positive")
    return min(GAP_BUCKETS - 1, int(math.floor(math.log2(int(gap)))))


def frame_inputs(view: Mapping[str, Any], memory: Mapping[str, Any], stage_a: Mapping[str, Any], store: Mapping[str, Any], *,
                 vocabulary: int, length: int = TRAJECTORY_LENGTH, labels: Sequence[int] | None = None) -> dict[str, Any]:
    """The decoder's inputs for one frame, in the order of the sealed stage-A rows.

    ``labels`` gives the label of each entity of the recall union (entity-id order); None is the inference labelling
    0..N-1.  ``allowed[i, j]`` is true when (fragment i, entity j) is a sealed association row.
    """

    _require(int(stage_a["tick"]) == int(view["tick"]) and stage_a["frame_digest"] == view["frame_digest"], "stage_a_is_of_another_frame")
    fragments = {str(f["fragment_id"]): f for f in view["fragments"]}
    rows = [str(f) for f in stage_a["rows"]]
    entities = sorted({str(r["entity_id"]) for r in stage_a["association_rows"]})
    _require(len(entities) <= vocabulary, "recall_union_exceeds_the_vocabulary")
    if labels is None:
        labels = list(range(len(entities)))
    _require(len(labels) == len(entities) and len(set(labels)) == len(labels) and all(0 <= int(v) < vocabulary for v in labels),
             "labels_invalid")
    column = {entity_id: index for index, entity_id in enumerate(entities)}
    allowed = np.zeros((len(rows), len(entities)), dtype=bool)
    row_index = {fragment_id: index for index, fragment_id in enumerate(rows)}
    for r in stage_a["association_rows"]:
        allowed[row_index[str(r["fragment_id"])], column[str(r["entity_id"])]] = True
    tick = int(view["tick"])
    queries = observation_rows([observation(fragments[f], tick=tick) for f in rows], view)
    by_id = {str(e["entity_id"]): e for e in memory["entities"]}
    items, owner, gaps, latest = [], [], [], []
    for index, entity_id in enumerate(entities):
        keys = trajectory_keys(by_id[entity_id], length=length)
        for position, key in enumerate(keys):
            _require(key in store, "trajectory_observation_missing_from_store")
            items.append(store[key])
            owner.append(index)
            gaps.append(gap_bucket(tick - int(store[key]["tick"])))
            latest.append(position == len(keys) - 1)
    states = [lm.ENTITY_STATES.index(str(by_id[e]["state"])) for e in entities]
    return {"rows": rows, "entities": entities, "labels": [int(v) for v in labels], "allowed": allowed,
            "queries": queries, "tokens": observation_rows(items, view), "token_entity": np.asarray(owner, dtype=np.int64),
            "token_gap": np.asarray(gaps, dtype=np.int64), "token_latest": np.asarray(latest, dtype=bool),
            "token_tick": np.asarray([int(o["tick"]) for o in items], dtype=np.int64),
            "entity_state": np.asarray(states, dtype=np.int64)}


def augment(inputs: Mapping[str, Any], rng: np.random.Generator, *, occlusion: float = OCCLUSION_PROBABILITY,
            switch: float = SWITCH_PROBABILITY) -> dict[str, Any]:
    """Training only: drop tokens (never an entity's latest) and exchange the ID words of two tokens at one past tick.

    Returns the inputs with ``token_keep`` and ``token_label_entity`` (whose ID word each kept token carries).
    """

    count = len(inputs["token_entity"])
    keep = inputs["token_latest"] | (rng.random(count) >= occlusion)
    carrier = inputs["token_entity"].copy()
    for tick in np.unique(inputs["token_tick"][keep]):
        at = np.flatnonzero(keep & (inputs["token_tick"] == tick))
        if len(np.unique(inputs["token_entity"][at])) >= 2 and rng.random() < switch:
            first, second = rng.choice(at, size=2, replace=False)
            while inputs["token_entity"][first] == inputs["token_entity"][second]:
                first, second = rng.choice(at, size=2, replace=False)
            carrier[first], carrier[second] = carrier[second], carrier[first]
    return {**inputs, "token_keep": keep, "token_label_entity": carrier}


# --------------------------------------------------------------------------
# 2. the decoder (torch)
# --------------------------------------------------------------------------

def _decoder_class() -> Any:
    import torch

    class Layer(torch.nn.Module):
        def __init__(self, *, self_attention: bool) -> None:
            super().__init__()
            self.self_attention = torch.nn.MultiheadAttention(MODEL_DIM, HEADS, batch_first=True) if self_attention else None
            self.self_norm = torch.nn.LayerNorm(MODEL_DIM) if self_attention else None
            self.cross_attention = torch.nn.MultiheadAttention(MODEL_DIM, HEADS, batch_first=True)
            self.cross_norm = torch.nn.LayerNorm(MODEL_DIM)
            self.feed_forward = torch.nn.Sequential(torch.nn.Linear(MODEL_DIM, FFN_DIM), torch.nn.GELU(), torch.nn.Linear(FFN_DIM, MODEL_DIM))
            self.ffn_norm = torch.nn.LayerNorm(MODEL_DIM)
            self.gap_bias = torch.nn.Parameter(torch.zeros(GAP_BUCKETS + 1, HEADS))  # the last bucket is the null key

        def forward(self, x, query_pad, keys, key_bucket, key_pad):
            if self.self_attention is not None:
                x = self.self_norm(x + self.self_attention(x, x, x, key_padding_mask=query_pad, need_weights=False)[0])
            bias = self.gap_bias[key_bucket]  # (B, L, H)
            bias = bias.masked_fill(key_pad.unsqueeze(-1), float("-inf")).permute(0, 2, 1)  # (B, H, L)
            mask = bias.unsqueeze(2).expand(-1, -1, x.shape[1], -1).reshape(-1, x.shape[1], keys.shape[1])
            x = self.cross_norm(x + self.cross_attention(x, keys, keys, attn_mask=mask, need_weights=False)[0])
            return self.ffn_norm(x + self.feed_forward(x))

    class IDDecoder(torch.nn.Module):
        def __init__(self, *, observation_width: int, vocabulary: int) -> None:
            super().__init__()
            self.observation_width, self.vocabulary = int(observation_width), int(vocabulary)
            self.embed = torch.nn.Sequential(torch.nn.LayerNorm(observation_width), torch.nn.Linear(observation_width, TOKEN_DIM))
            self.state_words = torch.nn.Embedding(len(lm.ENTITY_STATES), TOKEN_DIM)
            self.id_words = torch.nn.Embedding(vocabulary + 1, ID_DIM)  # index ``vocabulary`` is the newborn word
            self.null_key = torch.nn.Parameter(torch.zeros(MODEL_DIM))
            self.layers = torch.nn.ModuleList(Layer(self_attention=index > 0) for index in range(LAYERS))
            self.classifier = torch.nn.Linear(MODEL_DIM, vocabulary + 1)

        def forward(self, batch: Mapping[str, Any]):
            """``batch`` from ``collate``; returns logits (B, F, vocabulary + 1)."""

            newborn = self.id_words.weight[self.vocabulary]
            queries = self.embed(batch["queries"])
            x = torch.cat([queries, newborn.expand(*queries.shape[:2], ID_DIM)], dim=-1)
            content = self.embed(batch["tokens"]) + self.state_words(batch["token_state"])
            keys = torch.cat([content, self.id_words(batch["token_label"])], dim=-1)
            keys = torch.cat([self.null_key.expand(keys.shape[0], 1, MODEL_DIM), keys], dim=1)
            key_pad = torch.cat([torch.zeros_like(batch["token_pad"][:, :1]), batch["token_pad"]], dim=1)
            bucket = torch.cat([torch.full_like(batch["token_gap"][:, :1], GAP_BUCKETS), batch["token_gap"]], dim=1)
            for layer in self.layers:
                x = layer(x, batch["query_pad"], keys, bucket, key_pad)
            return self.classifier(x)

    return IDDecoder


def make_decoder(*, observation_width: int, vocabulary: int, seed: int) -> Any:
    import torch

    _require(type(seed) is int and seed >= 0, "seed_invalid")
    torch.manual_seed(seed)
    return _decoder_class()(observation_width=observation_width, vocabulary=vocabulary)


def parameter_count(decoder: Any) -> int:
    return int(sum(p.numel() for p in decoder.parameters()))


def collate(frames: Sequence[Mapping[str, Any]], *, device: str = "cpu") -> dict[str, Any]:
    """Pad a list of ``frame_inputs`` (optionally ``augment``ed) into one batch.

    Tokens dropped by ``augment`` are left out; a token carries the ID word of ``token_label_entity`` (itself when
    not augmented).  ``choices`` masks, per fragment, the labels of its sealed rows plus the newborn word.
    """

    import torch

    _require(bool(frames), "empty_batch")
    rows_max = max(len(f["rows"]) for f in frames)
    kept = [np.flatnonzero(f.get("token_keep", np.ones(len(f["token_entity"]), dtype=bool))) for f in frames]
    tokens_max = max(1, max(len(k) for k in kept))
    widths = {f["queries"].shape[1] for f in frames if len(f["rows"])} | {f["tokens"].shape[1] for f in frames if len(f["token_entity"])}
    _require(len(widths) == 1, "observation_width_differs_within_the_batch")
    width = widths.pop()
    queries = np.zeros((len(frames), rows_max, width), dtype=np.float32)
    query_pad = np.ones((len(frames), rows_max), dtype=bool)
    tokens = np.zeros((len(frames), tokens_max, width), dtype=np.float32)
    token_pad = np.ones((len(frames), tokens_max), dtype=bool)
    token_state = np.zeros((len(frames), tokens_max), dtype=np.int64)
    token_label = np.zeros((len(frames), tokens_max), dtype=np.int64)
    token_gap = np.zeros((len(frames), tokens_max), dtype=np.int64)
    for b, (f, k) in enumerate(zip(frames, kept)):
        n = len(f["rows"])
        if n:
            queries[b, :n] = f["queries"]
            query_pad[b, :n] = False
        if len(k):
            labels = np.asarray(f["labels"], dtype=np.int64)
            carrier = f.get("token_label_entity", f["token_entity"])
            tokens[b, :len(k)] = f["tokens"][k]
            token_pad[b, :len(k)] = False
            token_state[b, :len(k)] = f["entity_state"][f["token_entity"][k]]
            token_label[b, :len(k)] = labels[carrier[k]]
            token_gap[b, :len(k)] = f["token_gap"][k]
    as_tensor = lambda a: torch.as_tensor(a, device=device)  # noqa: E731
    return {"queries": as_tensor(queries), "query_pad": as_tensor(query_pad), "tokens": as_tensor(tokens),
            "token_pad": as_tensor(token_pad), "token_state": as_tensor(token_state), "token_label": as_tensor(token_label),
            "token_gap": as_tensor(token_gap)}


def choice_mask(inputs: Mapping[str, Any], *, vocabulary: int) -> np.ndarray:
    """(F, vocabulary + 1): the labels of each fragment's sealed rows and the newborn word."""

    mask = np.zeros((len(inputs["rows"]), vocabulary + 1), dtype=bool)
    labels = np.asarray(inputs["labels"], dtype=np.int64)
    for i in range(len(inputs["rows"])):
        mask[i, labels[inputs["allowed"][i]]] = True
    mask[:, vocabulary] = True
    return mask


def masked_log_softmax(logits: Any, mask: Any) -> Any:
    import torch

    return torch.log_softmax(logits.masked_fill(~mask, float("-inf")), dim=-1)


def frame_loss(decoder: Any, frames: Sequence[Mapping[str, Any]], targets: Sequence[Sequence[str | None]], *,
               device: str = "cpu") -> Any:
    """Mean per-fragment cross-entropy over the choices of each fragment (Rb-ERI's association loss form).

    ``targets[b][i]`` is the teacher's entity id for fragment i of frame b, ``la.BIRTH_COLUMN_PREFIX`` + fragment id
    for BIRTH, or None for a fragment the frozen loss excludes.
    """

    import torch

    _require(len(frames) == len(targets), "targets_do_not_match_frames")
    batch = collate(frames, device=device)
    logits = decoder(batch)
    vocabulary = decoder.vocabulary
    terms = []
    for b, (f, t) in enumerate(zip(frames, targets)):
        _require(len(t) == len(f["rows"]), "targets_do_not_match_rows")
        mask = torch.as_tensor(choice_mask(f, vocabulary=vocabulary), device=device)
        log_p = masked_log_softmax(logits[b, :len(f["rows"])], mask)
        label_of = dict(zip(f["entities"], f["labels"]))
        for i, target in enumerate(t):
            if target is None:
                continue
            if str(target).startswith(la.BIRTH_COLUMN_PREFIX):
                _require(str(target) == la.BIRTH_COLUMN_PREFIX + f["rows"][i], "birth_target_of_another_fragment")
                index = vocabulary
            else:
                _require(str(target) in label_of, "target_outside_the_recall")
                index = label_of[str(target)]
                _require(bool(mask[i, index]), "target_not_a_sealed_row_of_the_fragment")
            terms.append(-log_p[i, index])
    _require(bool(terms), "no_target_in_batch")
    return torch.stack(terms).mean()


# --------------------------------------------------------------------------
# 3. the scorer and the frame wrapper
# --------------------------------------------------------------------------

class IDDecScorer:
    """Logits keyed exactly by the sealed rows, from the decoder; existence from the given MLP scorer (Lifecycle).

    ``bind`` hands it the frame's view, M_{t-1} and the store before the frozen runner calls it.
    """

    def __init__(self, decoder: Any, *, existence: Any = None, device: str = "cpu", length: int = TRAJECTORY_LENGTH) -> None:
        self.decoder = decoder.to(device).eval()
        self.existence = existence
        self.device = device
        self.length = length
        self.context: dict[str, Any] | None = None

    def bind(self, view: Mapping[str, Any], memory: Mapping[str, Any], store: Mapping[str, Any]) -> None:
        self.context = {"view": view, "memory": memory, "store": store}

    def association_and_birth_logits(self, stage_a: Mapping[str, Any]) -> dict[str, Any]:
        import torch

        _require(self.context is not None, "scorer_not_bound_to_the_frame")
        context, self.context = self.context, None
        vocabulary = self.decoder.vocabulary
        inputs = frame_inputs(context["view"], context["memory"], stage_a, context["store"], vocabulary=vocabulary, length=self.length)
        association: dict[str, float] = {}
        birth: dict[str, float] = {}
        if not inputs["rows"]:
            return {"association_logits": association, "birth_logits": birth}
        with torch.no_grad():
            logits = self.decoder(collate([inputs], device=self.device))[0, :len(inputs["rows"])]
            mask = torch.as_tensor(choice_mask(inputs, vocabulary=vocabulary), device=self.device)
            log_p = masked_log_softmax(logits, mask).cpu().numpy().astype(np.float64)
        label_of = dict(zip(inputs["entities"], inputs["labels"]))
        row_index = {f: i for i, f in enumerate(inputs["rows"])}
        for r in stage_a["association_rows"]:
            f, e = str(r["fragment_id"]), str(r["entity_id"])
            association[f"{f}|{e}"] = float(log_p[row_index[f], label_of[e]])
        for f, i in row_index.items():
            birth[f] = float(log_p[i, vocabulary])
        return {"association_logits": association, "birth_logits": birth}

    def existence_logits(self, rows: Sequence[Mapping[str, Any]], order: Sequence[str]) -> dict[str, float]:
        _require(self.existence is not None, "cell_has_no_existence_head")
        return self.existence.existence_logits(rows, order)


def initial_state(*, episode_id: str, cell: str) -> dict[str, Any]:
    _require(cell in CELLS, f"cell_unknown:{cell}")
    return {"cell": cell, "runner": lr.initial_state(episode_id=episode_id, arm=CELLS[cell]), "store": {}}


def run_frame(state: Mapping[str, Any], cache_frame: Mapping[str, Any], *, config: Mapping[str, Any], policy: Mapping[str, Any],
              descriptor: str, projector: Any = None, scorer: Any) -> dict[str, Any]:
    """One frame of a cell: bind the scorer, run the frozen runner, then add the frame's fragments to the store.

    ``scorer`` is an ``IDDecScorer``, or for check C-F1 any object with the same three methods.  The store is
    pruned to what M_t's evidence names, so a rolled-back frame leaves it as before.
    """

    view = lr.assignment_frame(cache_frame, descriptor=descriptor, projector=projector, entity_geometry_by_id={})
    runner = state["runner"]
    scorer.bind(view, runner["memory"], state["store"])
    step = lr.run_frame(runner, cache_frame, arm=CELLS[state["cell"]], config=config, policy=policy,
                        descriptor=descriptor, projector=projector, scorer=scorer)
    _require(getattr(scorer, "context", None) is None, "scorer_was_not_called_on_the_bound_frame")
    store = prune_store(store_frame(state["store"], view), step["state"]["memory"],
                        length=getattr(scorer, "length", TRAJECTORY_LENGTH))
    return {**step, "state": {"cell": state["cell"], "runner": step["state"], "store": store}}


def run_episode(frames: Sequence[Mapping[str, Any]], *, episode_id: str, cell: str, config: Mapping[str, Any],
                policy: Mapping[str, Any], descriptor: str, projector: Any = None, scorer: Any):
    state = initial_state(episode_id=episode_id, cell=cell)
    for frame in frames:
        step = run_frame(state, frame, config=config, policy=policy, descriptor=descriptor, projector=projector, scorer=scorer)
        state = step["state"]
        yield step


__all__ = [
    "CELLS", "FFN_DIM", "GAP_BUCKETS", "HEADS", "IDDecScorer", "IDDecoderError", "LAYERS", "MODEL_DIM",
    "TRAJECTORY_LENGTH", "augment", "choice_mask", "collate", "frame_inputs", "frame_loss", "gap_bucket",
    "initial_state", "make_decoder", "observation", "parameter_count", "prune_store", "run_episode", "run_frame",
    "store_frame", "trajectory_keys", "yaw_frame",
]
