"""Trim the trainer's batch-wide padding before every model forward (training-only).

TRL pads every completion of a generation batch (256 rows here) to the longest
completion and every prompt to the longest prompt, then runs each forward on that
padded width: the reference log-probs, the KL diagnostic pass and every 4-row loss
micro-batch. On the 2026-10-28 smoke run 19 of 20 steps had a 10,240-token
completion and the padded prompt width was 8-14k tokens, so most of the update time
went to padding.

This subclass runs each forward chunk on the columns its rows attend (dropping left
prompt padding and right completion padding shared by the whole chunk) and restores
the original width afterwards, so every tensor outside the forward keeps its shape.
Rows of similar length share a chunk, which leaves less padding to begin with: the
no-grad scoring passes (reference log-probs, KL diagnostics) chunk the rows longest
first and return them in their original order, and the loss micro-batches are
regrouped the same way. Equal lengths are ordered by the row's position in the
generation batch (``ROW_KEY``), so the shuffled loss micro-batches hold exactly the
rows of the scoring chunks. Each loss forward therefore runs on the same rows and
window as the reference forward of those rows, and every column it reads was scored.

The trimmed forward computes the same loss; only floating-point rounding differs
(other kernel shapes; measured 0.014 mean |delta logp| on the real model in bf16,
the same as padded against unpadded single rows):

- Right padding comes after every real token and attention is causal.
- Left padding is masked out of attention. The Qwen3.5 text model numbers positions
  0..W-1 regardless of the mask, so trimming shifts every token of a row by the same
  amount, and rotary embeddings depend only on relative positions. Its Gated
  DeltaNet layers zero padding states before mixing (``apply_mask_to_padding_states``),
  so padding carries no recurrent state either.
- Loss-bearing tokens are attended tokens (``completion_mask`` is part of the
  attention mask), so a trimmed column never carries loss. A truncated row's masked
  completion columns can be trimmed; their values were never used.
- DAPO divides by ``num_items_in_batch``, the token count of the whole generation
  batch, so which rows share a micro-batch does not change the summed gradient.

That argument holds only under the settings ``check_preconditions`` enforces at
construction. TRL's logged ``kl`` and ``clip_ratio`` are equal-weight means of one
token-mean per micro-batch; with length-grouped micro-batches they become
length-stratified means, not comparable with untrimmed runs. Compare runs on the
``diag/`` metrics, which are computed over the whole batch.

Multimodal inputs index rows and images by position, so any batch carrying them is
passed through untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Final, NoReturn, cast, final, override

from secllm_grpo.training.kl_diagnostics import publish_summary

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    import torch

METRIC_PREFIX: Final = "pad/"
# Added to every scored generation batch: the row's position, a 1-D int64 tensor.
ROW_KEY: Final = "padding_trim_row"
# Marks a loss micro-batch produced by ``group_micro_batches``.
GROUPED_KEY: Final = "padding_trim_grouped"
INTERNAL_KEYS: Final = (ROW_KEY, GROUPED_KEY)
PROMPT_KEYS: Final = ("prompt_ids", "prompt_mask")
# Per-token tensors a GRPOTrainer micro-batch can carry, all (rows, completion width).
COMPLETION_KEYS: Final = (
    "completion_ids",
    "completion_mask",
    "tool_mask",
    "old_per_token_logps",
    "ref_per_token_logps",
    "sampling_per_token_logps",
    "importance_sampling_ratio",
    "advantages",
)
# Multimodal fields index rows, images or tiles by position: never trimmed or regrouped.
PASSTHROUGH_KEYS: Final = (
    "pixel_values",
    "image_grid_thw",
    "pixel_attention_mask",
    "spatial_shapes",
    "image_sizes",
    "token_type_ids",
    "mm_token_type_ids",
    "image_position_ids",
    "num_images",
    "num_tiles",
)
# Loss types normalised by the whole generation batch's token count.
BATCH_NORMALISED_LOSSES: Final = ("dapo", "cispo", "vespo")


@final
class PaddingTrimError(ValueError):
    """A batch or trainer setting does not fit what the trimming relies on."""

    __slots__: ClassVar[tuple[str, ...]] = ("code",)

    def __init__(self, code: str) -> None:
        """Retain only a stable content-free failure code."""
        self.code = code
        super().__init__(code)

    @override
    def __str__(self) -> str:
        return f"padding trim rejected ({self.code})"


def _reject(code: str) -> NoReturn:
    raise PaddingTrimError(code)


def check_preconditions(trainer: object) -> None:
    """Reject trainer settings under which trimming or regrouping changes the loss.

    - The loss must be normalised by the whole generation batch (DAPO, CISPO,
      VESPO); BNPO normalises per micro-batch and LUSPO by the padded shape.
    - Every optimizer step must cover whole generation batches; otherwise one step
      would see only one length band of the regrouped micro-batches.
    - Entropy masking, the entropy bonus and the MoE aux loss are per-micro-batch
      statistics that regrouping would change.
    - Evaluation scores a whole batch in one window against references chunked
      differently, so it is not supported.
    """
    args = getattr(trainer, "args", None)
    if getattr(trainer, "loss_type", None) not in BATCH_NORMALISED_LOSSES:
        _reject("loss_type_unsupported")
    accumulation = getattr(args, "gradient_accumulation_steps", None)
    generation = getattr(args, "steps_per_generation", None)
    if (
        not isinstance(accumulation, int)
        or not isinstance(generation, int)
        or generation < 1
        or accumulation % generation != 0
    ):
        _reject("generation_window_unsupported")
    if getattr(trainer, "top_entropy_quantile", 1.0) != 1.0:
        _reject("entropy_mask_unsupported")
    if getattr(trainer, "_entropy_bonus_enabled", False):
        _reject("entropy_bonus_unsupported")
    if getattr(trainer, "aux_loss_enabled", False):
        _reject("aux_loss_unsupported")
    strategy = getattr(args, "eval_strategy", "no")
    if str(getattr(strategy, "value", strategy)) != "no":
        _reject("eval_unsupported")


@dataclass(frozen=True, slots=True)
class TrimWindow:
    """Columns ``[start, stop)`` of a ``prompt_width``-prefixed sequence to keep."""

    start: int
    stop: int
    prompt_width: int

    @property
    def completion_width(self) -> int:
        """Completion columns kept; always at least one."""
        return self.stop - self.prompt_width


def trim_window(
    first: int | None, last: int | None, *, prompt_width: int, width: int
) -> TrimWindow:
    """Smallest window holding columns ``first..last`` (the attended span).

    The window always keeps the last prompt column and the first completion column,
    because the first completion token is scored from the last prompt position.
    ``first``/``last`` are ``None`` when nothing in the chunk is attended.
    """
    if not 0 < prompt_width < width:
        _reject("trim_shape")
    if (first is None) != (last is None):
        _reject("trim_bounds")
    if first is None or last is None:
        return TrimWindow(prompt_width - 1, prompt_width + 1, prompt_width)
    if not 0 <= first <= last < width:
        _reject("trim_bounds")
    return TrimWindow(
        min(first, prompt_width - 1), max(last + 1, prompt_width + 1), prompt_width
    )


def length_order(
    lengths: Sequence[int], positions: Sequence[int] | None = None
) -> list[int]:
    """Row indices, longest first; equal lengths by ``positions`` (default: index).

    The scoring passes see the generation batch in its own order and the loss
    micro-batches see it shuffled; ordering ties by the rows' generation-batch
    positions makes both cut the same rows into the same chunks.
    """
    if positions is not None and len(positions) != len(lengths):
        _reject("order_positions_mismatch")
    return sorted(
        range(len(lengths)),
        key=lambda index: (
            -lengths[index],
            index if positions is None else positions[index],
        ),
    )


def _bounds(attention: torch.Tensor) -> tuple[int | None, int | None]:
    columns = attention.bool().any(dim=0).nonzero()
    if columns.numel() == 0:
        return None, None
    return int(columns[0].item()), int(columns[-1].item())


def _pad_columns(values: torch.Tensor, width: int) -> torch.Tensor:
    """Restore a trimmed per-token tensor to ``width`` columns with zeros."""
    import torch  # noqa: PLC0415

    missing = width - values.size(1)
    if missing < 0:
        _reject("trim_width")
    if missing == 0:
        return values
    filler = values.new_zeros((values.size(0), missing, *values.shape[2:]))
    return torch.cat([values, filler], dim=1)


def _ints(values: torch.Tensor) -> list[int]:
    items = cast("list[int]", values.tolist())  # pyright: ignore[reportUnknownMemberType]
    return [int(value) for value in items]


def _passthrough(batch: Mapping[str, object]) -> bool:
    return any(batch.get(key) is not None for key in PASSTHROUGH_KEYS)


@dataclass(frozen=True, slots=True)
class TrimmedBatch:
    """A loss micro-batch cut to its attended window, plus the share of cells kept."""

    inputs: dict[str, object]
    kept_fraction: float


def trim_micro_batch(inputs: Mapping[str, object]) -> TrimmedBatch:
    """Cut a GRPOTrainer micro-batch to the columns any of its rows attends.

    The returned inputs never carry this module's bookkeeping keys.
    """
    import torch  # noqa: PLC0415

    clean = {key: value for key, value in inputs.items() if key not in INTERNAL_KEYS}
    if _passthrough(clean):
        return TrimmedBatch(clean, 1.0)
    prompt_ids = cast("torch.Tensor", clean["prompt_ids"])
    completion_ids = cast("torch.Tensor", clean["completion_ids"])
    prompt_width = int(prompt_ids.size(1))
    completion_width = int(completion_ids.size(1))
    attention = torch.cat(
        [
            cast("torch.Tensor", clean["prompt_mask"]),
            cast("torch.Tensor", clean["completion_mask"]),
        ],
        dim=1,
    )
    first, last = _bounds(attention)
    window = trim_window(
        first, last, prompt_width=prompt_width, width=prompt_width + completion_width
    )
    kept = window.completion_width
    trimmed = dict(clean)
    for key in PROMPT_KEYS:
        trimmed[key] = cast("torch.Tensor", clean[key])[:, window.start :]
    for key, value in clean.items():
        if key in PROMPT_KEYS or not isinstance(value, torch.Tensor):
            continue
        if value.ndim < 2 or value.size(1) != completion_width:  # noqa: PLR2004
            continue
        if key not in COMPLETION_KEYS:
            _reject("unknown_token_tensor")
        trimmed[key] = value[:, :kept]
    kept_cells = window.stop - window.start
    return TrimmedBatch(trimmed, kept_cells / (prompt_width + completion_width))


def _merge(values: Sequence[object]) -> object:
    import torch  # noqa: PLC0415

    first = values[0]
    if first is None:
        if any(value is not None for value in values):
            _reject("group_mixed_none")
        return None
    if isinstance(first, torch.Tensor):
        tensors = cast("list[torch.Tensor]", list(values))
        if first.ndim == 0:
            if any(not torch.equal(tensor, first) for tensor in tensors):
                _reject("group_scalar_mismatch")
            return first
        return torch.cat(tensors, dim=0)
    if any(value != first for value in values):
        _reject("group_value_mismatch")
    return first


def group_micro_batches(
    micro_batches: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    """Regroup equal-size micro-batches so each holds rows of similar length.

    Rows are ordered by attended tokens (prompt plus completion), longest first,
    equal lengths by generation-batch position (``ROW_KEY``), exactly as the scoring
    passes chunk them, and cut into the same number of micro-batches of the same
    size. Every row appears exactly once with all of its fields; each result is
    marked with ``GROUPED_KEY``.
    """
    import torch  # noqa: PLC0415

    if not micro_batches:
        return []
    if any(_passthrough(batch) for batch in micro_batches):
        _reject("group_multimodal_unsupported")
    keys = tuple(micro_batches[0])
    if any(tuple(batch) != keys for batch in micro_batches):
        _reject("group_keys_mismatch")
    if ROW_KEY not in keys:
        _reject("group_row_index_missing")
    sizes = {
        int(cast("torch.Tensor", batch["prompt_ids"]).size(0))
        for batch in micro_batches
    }
    if len(sizes) != 1:
        _reject("group_size_mismatch")
    size = sizes.pop()
    merged = {key: _merge([batch[key] for batch in micro_batches]) for key in keys}
    attention = torch.cat(
        [
            cast("torch.Tensor", merged["prompt_mask"]),
            cast("torch.Tensor", merged["completion_mask"]),
        ],
        dim=1,
    )
    positions = cast("torch.Tensor", merged[ROW_KEY])
    order = length_order(_ints(attention.sum(dim=1)), _ints(positions))
    device = positions.device
    grouped: list[dict[str, object]] = []
    for start in range(0, len(order), size):
        index = torch.tensor(order[start : start + size], device=device)
        part: dict[str, object] = {}
        for key in keys:
            value = merged[key]
            if isinstance(value, torch.Tensor) and value.ndim > 0:
                part[key] = value[index.to(value.device)]
            else:
                part[key] = value
        part[GROUPED_KEY] = True
        grouped.append(part)
    return grouped


def regroup_buffer(
    buffer: Sequence[Mapping[str, object]], current: Mapping[str, object]
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Regroup a freshly built micro-batch buffer; return it and ``current``'s slot."""
    position = next(
        (index for index, item in enumerate(buffer) if item is current), None
    )
    if position is None:
        _reject("group_buffer_unmatched")
    grouped = group_micro_batches(buffer)
    return grouped, grouped[position]


type _Forward = Callable[
    [torch.Tensor, torch.Tensor, int],
    tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None],
]


def score_trimmed(
    forward: _Forward,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    logits_to_keep: int,
    *,
    chunk: int,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Run ``forward`` per row chunk on its attended window; same layout as TRL's.

    Rows never interact in a forward, so a batch larger than one chunk is chunked
    longest first and the results returned in the original order.
    """
    import torch  # noqa: PLC0415

    rows = int(input_ids.size(0))
    width = int(input_ids.size(1))
    prompt_width = width - logits_to_keep
    order = (
        length_order(_ints(attention_mask.sum(dim=1)))
        if rows > chunk
        else list(range(rows))
    )
    permuted = order != list(range(rows))
    index = torch.tensor(order, dtype=torch.long, device=input_ids.device)
    ordered_ids = input_ids[index] if permuted else input_ids
    ordered_mask = attention_mask[index] if permuted else attention_mask
    logps: list[torch.Tensor] = []
    entropies: list[torch.Tensor] = []
    aux_losses: list[torch.Tensor] = []
    for start in range(0, rows, chunk):
        ids = ordered_ids[start : start + chunk]
        mask = ordered_mask[start : start + chunk]
        first, last = _bounds(mask)
        window = trim_window(first, last, prompt_width=prompt_width, width=width)
        part, entropy, aux = forward(
            ids[:, window.start : window.stop],
            mask[:, window.start : window.stop],
            window.completion_width,
        )
        logps.append(_pad_columns(part, logits_to_keep))
        if entropy is not None:
            entropies.append(_pad_columns(entropy, logits_to_keep))
        if aux is not None:
            aux_losses.append(aux)
    all_logps = torch.cat(logps, dim=0)
    all_entropies = torch.cat(entropies, dim=0) if entropies else None
    if permuted:
        inverse = torch.empty_like(index)
        inverse[index] = torch.arange(rows, device=index.device)
        all_logps = all_logps[inverse]
        if all_entropies is not None:
            all_entropies = all_entropies[inverse]
    return (
        all_logps,
        all_entropies,
        torch.stack(aux_losses).mean() if aux_losses else None,
    )


class TrimmingBase:
    """The GRPOTrainer members the trimming subclass uses (nominal stand-in)."""

    _buffered_inputs: list[dict[str, object]] | None = None
    model: object = None

    def __init__(self, *args: object, **kwargs: object) -> None:
        """Accept GRPOTrainer's constructor arguments."""
        del args, kwargs

    def _generate_and_score_completions(self, inputs: object) -> Mapping[str, object]:
        del inputs
        raise NotImplementedError

    def _get_per_token_logps_and_entropies(  # noqa: PLR0913 - TRL's signature
        self,
        model: object,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        logits_to_keep: int,
        batch_size: int | None = None,
        compute_entropy: bool = False,
        compute_aux_loss: bool = False,
        **kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        del model, input_ids, attention_mask, logits_to_keep, batch_size
        del compute_entropy, compute_aux_loss, kwargs
        raise NotImplementedError

    def compute_loss(
        self,
        model: object,
        inputs: Mapping[str, object],
        return_outputs: bool = False,
        num_items_in_batch: object = None,
    ) -> object:
        del model, inputs, return_outputs, num_items_in_batch
        raise NotImplementedError

    def _prepare_inputs(self, generation_batch: object) -> Mapping[str, object]:
        del generation_batch
        raise NotImplementedError


def padding_trim_trainer_class(base: type[TrimmingBase]) -> type[TrimmingBase]:
    """Subclass ``base`` (GRPOTrainer) so every forward runs on its attended window."""

    class PaddingTrimTrainer(base):
        _buffered_inputs: list[dict[str, object]] | None

        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **kwargs)
            check_preconditions(self)

        @override
        def _generate_and_score_completions(
            self, inputs: object
        ) -> Mapping[str, object]:
            import torch  # noqa: PLC0415

            output = super()._generate_and_score_completions(inputs)
            prompt_ids = cast("torch.Tensor", output["prompt_ids"])
            cast("dict[str, object]", output)[ROW_KEY] = torch.arange(
                int(prompt_ids.size(0)), device=prompt_ids.device
            )
            return output

        @override
        def _get_per_token_logps_and_entropies(
            self,
            model: object,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            logits_to_keep: int,
            batch_size: int | None = None,
            compute_entropy: bool = False,
            compute_aux_loss: bool = False,
            **kwargs: object,
        ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
            if any(value is not None for value in kwargs.values()):
                return super()._get_per_token_logps_and_entropies(
                    model,
                    input_ids,
                    attention_mask,
                    logits_to_keep,
                    batch_size,
                    compute_entropy,
                    compute_aux_loss,
                    **kwargs,
                )

            def forward(
                ids: torch.Tensor, mask: torch.Tensor, keep: int
            ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
                return super(
                    PaddingTrimTrainer, self
                )._get_per_token_logps_and_entropies(
                    model,
                    ids,
                    mask,
                    keep,
                    int(ids.size(0)),
                    compute_entropy,
                    compute_aux_loss,
                )

            return score_trimmed(
                forward,
                input_ids,
                attention_mask,
                logits_to_keep,
                chunk=batch_size or int(input_ids.size(0)),
            )

        @override
        def compute_loss(
            self,
            model: object,
            inputs: Mapping[str, object],
            return_outputs: bool = False,
            num_items_in_batch: object = None,
        ) -> object:
            # A training micro-batch that skipped the regroup would read reference
            # values from outside the windows they were scored in.
            training = bool(getattr(self.model, "training", False))
            if training and inputs.get(GROUPED_KEY) is not True:
                _reject("ungrouped_micro_batch")
            trimmed = trim_micro_batch(inputs)
            publish_summary(
                self, {"kept_fraction": trimmed.kept_fraction}, prefix=METRIC_PREFIX
            )
            return super().compute_loss(
                model,
                trimmed.inputs,
                return_outputs=return_outputs,
                num_items_in_batch=num_items_in_batch,
            )

        @override
        def _prepare_inputs(self, generation_batch: object) -> Mapping[str, object]:
            before = self._buffered_inputs
            batch = super()._prepare_inputs(generation_batch)
            after = self._buffered_inputs
            # TRL rebuilds the buffer (a new list) only when it generated a batch.
            if after is None or after is before:
                return batch
            grouped, current = regroup_buffer(after, batch)
            self._buffered_inputs = grouped
            return current

    return PaddingTrimTrainer
