# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Combine context-parallel attention across hosts by log-sum-exp, over a RoCE all-gather.

Under decode context parallelism every rank attends all heads over its share of the
context and keeps its own head shard of the combined result. Ranks on one host
exchange shards through b12x's PCIe reduce-scatter. Ranks on separate hosts pack, per
row, the partial outputs and natural-log LSEs of every other rank's head shard, in
rank order without their own, and all-gather the packs. Each rank then merges its own
shard from its local partial and the block each peer packed for it.

A pack row holds (W - 1) * H/W * D BF16 partial values, then (W - 1) * H/W FP32 LSEs
stored as BF16 pairs.
"""

import torch
import triton
import triton.language as tl


def pack_width(world, heads, head_dim):
    """BF16 elements in one row's pack of `heads` total heads."""
    return (world - 1) * (heads // world) * (head_dim + 2)


@triton.jit
def _pack(Partial, Lse, Send, SendLse, Rank, send_stride, send_lse_stride, WORLD: tl.constexpr,
          LOCAL: tl.constexpr, DIM: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1)
    head = tl.program_id(2)
    rank = tl.load(Rank).to(tl.int32)
    # Blocks follow rank order and skip this rank's own shard.
    target = block + (block >= rank).to(tl.int32)
    source = row * WORLD * LOCAL + target * LOCAL + head
    columns = tl.arange(0, DIM)
    tl.store(Send + row * send_stride + (block * LOCAL + head) * DIM + columns,
             tl.load(Partial + source * DIM + columns, eviction_policy="evict_first"))
    tl.store(SendLse + row * send_lse_stride + block * LOCAL + head, tl.load(Lse + source))


@triton.jit
def _merge(Received, ReceivedLse, Partial, Lse, Output, Rank, received_stride, received_lse_stride, pack_stride,
           pack_lse_stride, WORLD: tl.constexpr, LOCAL: tl.constexpr, DIM: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    rank = tl.load(Rank).to(tl.int32)
    columns = tl.arange(0, DIM)
    own = row * WORLD * LOCAL + rank * LOCAL + head
    own_lse = tl.load(Lse + own)
    # Each contributor's LSE for this head: this rank's own, else the block that peer packed for it.
    largest = own_lse
    for source in tl.static_range(WORLD):
        block = rank - (rank > source).to(tl.int32)
        lse = tl.load(ReceivedLse + row * received_lse_stride + source * pack_lse_stride + block * LOCAL + head,
                      mask=source != rank, other=-float("inf"))
        largest = tl.maximum(largest, lse)
    # A head no rank attended anything for combines to zero.
    base = tl.where(largest > -float("inf"), largest, 0.0)
    weight = tl.exp(own_lse - base)
    total = weight
    combined = tl.where(
        weight > 0,
        weight * tl.load(Partial + own * DIM + columns, eviction_policy="evict_first").to(tl.float32),
        0.0,
    )
    for source in tl.static_range(WORLD):
        block = rank - (rank > source).to(tl.int32)
        peer = source != rank
        lse = tl.load(ReceivedLse + row * received_lse_stride + source * pack_lse_stride + block * LOCAL + head,
                      mask=peer, other=-float("inf"))
        weight = tl.exp(lse - base)
        values = tl.load(Received + row * received_stride + source * pack_stride + (block * LOCAL + head) * DIM
                         + columns, mask=(columns < DIM) & peer, other=0.0, eviction_policy="evict_first")
        total += weight
        combined += tl.where(weight > 0, weight * values.to(tl.float32), 0.0)
    result = tl.where(total > 0, combined / total, 0.0)
    tl.store(Output + (row * LOCAL + head) * DIM + columns, result.to(Output.dtype.element_ty))


def _launch(kernel, grid, args, **meta):
    from torch.fx.experimental.proxy_tensor import get_proxy_mode

    if torch.compiler.is_compiling() or get_proxy_mode() is not None:
        torch.library.wrap_triton(kernel)[grid](*args, **meta)
    else:
        kernel[grid](*args, **meta)


def _lse_view(packs, world, heads, head_dim):
    """FP32 view of the LSE tails of [rows, packs * width] BF16 packs; row and pack strides in FP32 units."""
    values = (world - 1) * (heads // world) * head_dim
    return packs.view(torch.float32)[:, values // 2:]


def pack(partial, lse, send, rank, world):
    """Write every other rank's head shard of `partial` [rows, H, D] and `lse` [rows, H] into `send` [rows, width].

    `rank` is this rank as a one-element device tensor, so compiled forwards serve every rank.
    """
    rows, heads, dim = partial.shape
    send_lse = _lse_view(send, world, heads, dim)
    _launch(_pack, (rows, world - 1, heads // world), (partial, lse, send, send_lse, rank, send.stride(0),
            send.stride(0) // 2), WORLD=world, LOCAL=heads // world, DIM=dim, num_warps=4)


def merge(received, partial, lse, output, rank, world):
    """Combine this rank's head shard into `output` [rows, H/W, D] from its own partial and the gathered packs."""
    rows, heads, dim = partial.shape
    width = pack_width(world, heads, dim)
    received_lse = _lse_view(received, world, heads, dim)
    _launch(_merge, (rows, heads // world), (received, received_lse, partial, lse, output, rank,
            received.stride(0), received.stride(0) // 2, width, width // 2), WORLD=world, LOCAL=heads // world,
            DIM=dim, num_warps=4)


def create_head_exchange(
    group,
    device,
    *,
    max_rows,
    heads,
    head_dim,
    query_head_dim=None,
    ipc=None,
    threads=None,
    block_limit=None,
):
    """Allocate b12x staging for all-gathering head shards and LSE-combining partial attention.

    Queries may be wider than the combined values: latent attention gathers absorbed queries of
    `query_head_dim` and combines `head_dim` outputs.
    """
    import torch.distributed as dist
    from b12x.comm.pcie import DcpAllToAll

    world_size = dist.get_world_size(group)
    query_head_dim = head_dim if query_head_dim is None else query_head_dim
    if world_size < 2 or max_rows <= 0 or heads % world_size or head_dim % 8 or query_head_dim % 8:
        raise ValueError("head exchanges require multiple equal head shards and positive capacity")
    return DcpAllToAll.from_exchange_group(
        exchange_group=group,
        device=device,
        max_batch_size=max_rows,
        total_heads=heads,
        head_dim=head_dim,
        query_head_dim=query_head_dim,
        stream_affine=False,
        ipc=ipc,
        threads=threads,
        block_limit=block_limit,
    )


import itertools as _itertools
import weakref as _weakref

_OWNERS = _weakref.WeakValueDictionary()
_HANDLES = _itertools.count(1)
_FUSED_OWNERS = _weakref.WeakValueDictionary()
_FUSED_HANDLES = _itertools.count(1)


@torch.library.custom_op("flare::dcp3_var_q_gather", mutates_args=("output",))
def _dcp3_var_q_gather_op(query: torch.Tensor, output: torch.Tensor, handle: int) -> None:
    from hyperflare_recipes.components.collectives import _runtime_in_capture_context, enter_runtime_capture

    owner = _FUSED_OWNERS[handle]
    rt = owner.runtime
    launcher = owner._get_fused_launcher()
    def _run():
        launcher(
            query.data_ptr(),
            output.data_ptr(),
            rt._staging_ptrs,
            rt._signal_ptrs,
            rows=owner.rows,
            shard_capacity=rt.shard_capacity,
            blocks=rt.blocks,
        )
    if (
        query.is_cuda
        and torch.cuda.is_current_stream_capturing()
        and callable(getattr(rt, "capture", None))
        and not _runtime_in_capture_context(rt)
    ):
        with enter_runtime_capture(rt, stream=torch.cuda.current_stream(query.device)):
            _run()
    else:
        _run()


@_dcp3_var_q_gather_op.register_fake
def _fake_dcp3_var_q_gather(query, output, handle):
    pass


@torch.library.custom_op("flare::dcp3_var_lse_rs", mutates_args=("output",))
def _dcp3_var_lse_rs_op(
    partial: torch.Tensor,
    lse: torch.Tensor,
    output: torch.Tensor,
    handle: int,
) -> None:
    _FUSED_OWNERS[handle].run_direct(partial, lse, output)


@_dcp3_var_lse_rs_op.register_fake
def _fake_dcp3_var_lse_rs(partial, lse, output, handle):
    pass


@torch.library.custom_op("flare::pcie_lse_reduce_scatter", mutates_args=("output",))
def _lse_reduce_scatter(partial: torch.Tensor, lse: torch.Tensor, output: torch.Tensor, handle: int) -> None:
    owner = _OWNERS[handle]
    owner.runtime.lse_reduce_scatter(
        partial,
        lse,
        out=output,
        plan=owner.plan,
        is_lse_base_on_e=owner.is_lse_base_on_e,
    )


@_lse_reduce_scatter.register_fake
def _fake_lse_reduce_scatter(partial, lse, output, handle):
    pass


class PreparedLseReduceScatter:
    """Combine every rank's partial attention by natural-log LSE and keep this rank's heads.

    Partial outputs are [rows, heads, dim] over all heads with FP32 [rows, heads] LSE;
    the output holds this rank's contiguous head shard. Operations sharing the
    channel must execute serially on every rank. Over RoCEnante, ranks all-gather
    the shards each peer keeps through `staging` (send [rows, width] and received
    [rows, W * width] BF16, from head_exchange.pack_width) and merge locally;
    `rank` is this rank as a one-element device tensor.
    """

    def __init__(self, partial, lse, output, *, runtime, session, coordinator, name, staging=None, rank=None,
                 threads=None, block_limit=None, is_lse_base_on_e: bool = True):
        import torch.distributed as dist
        from b12x.comm import pcie
        from b12x.preparation import CollectiveRequirement, PreparedCall
        from hyperflare_recipes.components.collectives import PreparedAllGather, _roce
        from ignition.preparation.tuning import declare

        rows = partial.shape[0]
        self.is_lse_base_on_e = bool(is_lse_base_on_e)
        self.roce = _roce(runtime)
        if self.roce:
            if not self.is_lse_base_on_e:
                raise ValueError("RoCE head combination requires natural-log LSE (is_lse_base_on_e=True)")
            heads, dim = partial.shape[1:]
            world = runtime.world_size
            width = pack_width(world, heads, dim)
            send, received = (None, None) if staging is None else staging
            if (rank is None or send is None or heads % world or partial.dtype != torch.bfloat16
                    or lse.shape != (rows, heads) or lse.dtype != torch.float32
                    or output.shape != (rows, heads // world, dim) or output.dtype != torch.bfloat16
                    or send.shape[1:] != (width,) or received.shape[1:] != (world * width,)
                    or min(send.shape[0], received.shape[0]) < rows):
                raise ValueError("RoCE head combination requires BF16 partials, FP32 LSE, staging and the rank")
            self.output, self.rank, self.world = output, rank, world
            self.send, self.received = send[:rows], received[:rows]
            self.gather = PreparedAllGather(self.send, self.received, runtime=runtime, session=session,
                                            coordinator=coordinator, name=f"{name}.gather")
            return
        # Partials and outputs have the channel's value width, which a latent query may exceed.
        if (partial.shape != (rows, runtime.total_heads, runtime.head_dim) or partial.dtype != torch.bfloat16
                or lse.shape != (rows, runtime.total_heads) or lse.dtype != torch.float32
                or output.shape != (rows, runtime.heads_per_rank, runtime.head_dim)
                or output.dtype != torch.bfloat16 or not 0 < rows <= runtime.max_batch_size):
            raise ValueError("LSE reduce-scatter requires BF16 partials, FP32 LSE and a head shard of its channel")
        self.runtime, self.output = runtime, output
        call = {
            "partial_output": partial,
            "partial_lse": lse,
            "out": output,
            "is_lse_base_on_e": self.is_lse_base_on_e,
        }
        geometry = {key: value for key, value in (("threads", threads), ("block_limit", block_limit))
                    if value is not None}
        query = pcie.query_from_runtime(runtime, surface="DcpAllToAll.lse_reduce_scatter", call={**call, **geometry})
        self.plan = pcie.plan(query, runtime=runtime)
        if session is not None:
            ranks = tuple(dist.get_process_group_ranks(runtime.exchange_group))
            declare(session, (self.plan.request(name=name,
                prepare_call=lambda state: PreparedCall(run=lambda: state.run(**call), output=output,
                                                        owners=(runtime, partial, lse, output)),
                collective=CollectiveRequirement(key=name, ranks=ranks)),), coordinator=coordinator)
        self.handle = next(_HANDLES)
        _OWNERS[self.handle] = self

    def functional(self, *, session):
        self.output_layout = tuple(self.output.shape), tuple(self.output.stride()), self.output.dtype
        self.output = None
        if self.roce:
            self.send_layout = tuple(self.send.shape), self.send.dtype
            self.send = self.received = None
            self.gather.functional(session=session)
        return self

    def __call__(self, partial, lse):
        output = self.output
        if output is None:
            output = torch.empty_strided(self.output_layout[0], self.output_layout[1], dtype=self.output_layout[2], device=partial.device)
        if self.roce:
            send = self.send
            if send is None:
                send = torch.zeros(self.send_layout[0], dtype=self.send_layout[1], device=partial.device)
            pack(partial, lse, send, self.rank, self.world)
            received = self.gather(send)
            merge(received, partial, lse, output, self.rank, self.world)
            return output
        _lse_reduce_scatter(partial, lse, output, self.handle)
        return output


# ---------------------------------------------------------------------------
# Variable-Head 3-Rank SM-P2P Exchange (Zero-Pad Period-3 DCP=3)
# ---------------------------------------------------------------------------


def variable_pack_width(head_widths: tuple[int, int, int], head_dim: int) -> int:
    """Uniform BF16 pack width covering the largest peer-head payload across 3 variable-width ranks."""
    if len(head_widths) != 3 or any(type(h) is not int or h <= 0 for h in head_widths):
        raise ValueError(f"variable 3-rank head exchange requires 3 positive head counts, got {head_widths!r}")
    if type(head_dim) is not int or head_dim <= 0 or head_dim % 8 != 0:
        raise ValueError(f"head_dim must be a positive multiple of 8, got {head_dim!r}")
    max_pack_heads = sum(head_widths) - min(head_widths)
    return max_pack_heads * (head_dim + 2)


def _variable_peer_layout(head_widths: tuple[int, int, int], my_rank: int) -> dict[str, int]:
    """Compute static peer offsets and pack slots for 3-rank variable-width LSE exchange."""
    h0, h1, h2 = head_widths
    offsets = (0, h0, h0 + h1)
    peers = tuple(r for r in range(3) if r != my_rank)
    p0, p1 = peers
    # Each source rank s packs its two peers in ascending rank order starting at slot 0.
    slot_in_peer: dict[int, int] = {}
    for s in peers:
        s_peers = [r for r in range(3) if r != s]
        slot_in_peer[s] = 0 if s_peers[0] == my_rank else head_widths[s_peers[0]]
    return {
        "my_offset": offsets[my_rank],
        "my_heads": head_widths[my_rank],
        "p0": p0,
        "p1": p1,
        "p0_offset": offsets[p0],
        "p0_heads": head_widths[p0],
        "p1_offset": offsets[p1],
        "p1_heads": head_widths[p1],
        "src0_slot": slot_in_peer[p0],
        "src1_slot": slot_in_peer[p1],
    }


@triton.jit
def _unpack_variable_q_kernel(
    Received,
    Output,
    rank_stride,
    row_stride,
    head_stride,
    out_row_stride,
    out_head_stride,
    H0: tl.constexpr,
    H1: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    if head < H0:
        src_rank = 0
        src_head = head
    elif head < H0 + H1:
        src_rank = 1
        src_head = head - H0
    else:
        src_rank = 2
        src_head = head - H0 - H1
    cols = tl.arange(0, BLOCK_D)
    mask = cols < DIM
    src_ptr = Received + src_rank * rank_stride + row * row_stride + src_head * head_stride + cols
    dst_ptr = Output + row * out_row_stride + head * out_head_stride + cols
    tl.store(dst_ptr, tl.load(src_ptr, mask=mask, eviction_policy="evict_first"), mask=mask)


@triton.jit
def _pack_variable_lse_kernel(
    Partial,
    Lse,
    Send,
    SendLse,
    partial_row_stride,
    partial_head_stride,
    lse_row_stride,
    send_row_stride,
    send_lse_row_stride,
    P0_OFFSET: tl.constexpr,
    P0_HEADS: tl.constexpr,
    P1_OFFSET: tl.constexpr,
    DIM: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.program_id(1)
    global_head = (P0_OFFSET + slot) if slot < P0_HEADS else (P1_OFFSET + (slot - P0_HEADS))
    cols = tl.arange(0, DIM)
    vals = tl.load(
        Partial + row * partial_row_stride + global_head * partial_head_stride + cols,
        eviction_policy="evict_first",
    )
    tl.store(Send + row * send_row_stride + slot * DIM + cols, vals)
    lse_val = tl.load(Lse + row * lse_row_stride + global_head)
    tl.store(SendLse + row * send_lse_row_stride + slot, lse_val)


@triton.jit
def _merge_variable_lse_kernel(
    Received,
    ReceivedLse,
    Partial,
    Lse,
    Output,
    rec_rank_stride,
    rec_row_stride,
    rec_lse_rank_stride,
    rec_lse_row_stride,
    partial_row_stride,
    partial_head_stride,
    lse_row_stride,
    out_row_stride,
    out_head_stride,
    MY_OFFSET: tl.constexpr,
    P0: tl.constexpr,
    P1: tl.constexpr,
    SRC0_SLOT: tl.constexpr,
    SRC1_SLOT: tl.constexpr,
    DIM: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    cols = tl.arange(0, DIM)
    own_head = MY_OFFSET + head
    own_lse = tl.load(Lse + row * lse_row_stride + own_head)
    lse0 = tl.load(ReceivedLse + P0 * rec_lse_rank_stride + row * rec_lse_row_stride + (SRC0_SLOT + head))
    lse1 = tl.load(ReceivedLse + P1 * rec_lse_rank_stride + row * rec_lse_row_stride + (SRC1_SLOT + head))

    largest = tl.maximum(own_lse, tl.maximum(lse0, lse1))
    base = tl.where(largest > -float("inf"), largest, 0.0)
    w_own = tl.exp(own_lse - base)
    w0 = tl.exp(lse0 - base)
    w1 = tl.exp(lse1 - base)
    total = w_own + w0 + w1

    v_own = tl.load(
        Partial + row * partial_row_stride + own_head * partial_head_stride + cols,
        eviction_policy="evict_first",
    ).to(tl.float32)
    v0 = tl.load(
        Received + P0 * rec_rank_stride + row * rec_row_stride + (SRC0_SLOT + head) * DIM + cols,
        eviction_policy="evict_first",
    ).to(tl.float32)
    v1 = tl.load(
        Received + P1 * rec_rank_stride + row * rec_row_stride + (SRC1_SLOT + head) * DIM + cols,
        eviction_policy="evict_first",
    ).to(tl.float32)

    combined = (
        tl.where(w_own > 0, w_own * v_own, 0.0)
        + tl.where(w0 > 0, w0 * v0, 0.0)
        + tl.where(w1 > 0, w1 * v1, 0.0)
    )
    result = tl.where(total > 0, combined / total, 0.0)
    tl.store(
        Output + row * out_row_stride + head * out_head_stride + cols,
        result.to(Output.dtype.element_ty),
    )


class PreparedVariableHeadGather:
    """Gather variable-width absorbed queries ``(H0, H1, H2)`` -> ``[rows, H0+H1+H2, D]`` over SM-P2P."""

    def __init__(
        self,
        query: torch.Tensor,
        output: torch.Tensor,
        *,
        head_widths: tuple[int, int, int],
        my_rank: int,
        runtime,
        session,
        coordinator,
        name: str,
        staging: tuple[torch.Tensor | None, torch.Tensor] | None = None,
    ) -> None:
        from hyperflare_recipes.components.collectives import PreparedAllGather
        from ignition.preparation.tuning import register_finalizer

        if len(head_widths) != 3 or not 0 <= my_rank < 3:
            raise ValueError(f"PreparedVariableHeadGather requires 3 head widths and rank in 0..2, got {head_widths!r}, {my_rank!r}")
        h0, h1, h2 = (int(h) for h in head_widths)
        total_heads = h0 + h1 + h2
        max_heads = max(h0, h1, h2)
        my_heads = (h0, h1, h2)[my_rank]
        rows, q_heads, dim = int(query.shape[0]), int(query.shape[1]), int(query.shape[2])
        if (
            query.ndim != 3
            or query.dtype != torch.bfloat16
            or q_heads != my_heads
            or tuple(output.shape) != (rows, total_heads, dim)
            or output.dtype != torch.bfloat16
            or output.device != query.device
        ):
            raise ValueError(
                f"PreparedVariableHeadGather requires BF16 query [{rows}, {my_heads}, {dim}] "
                f"and output [{rows}, {total_heads}, {dim}] on one device"
            )
        self.head_widths = (h0, h1, h2)
        self.my_rank = int(my_rank)
        self.my_heads = my_heads
        self.max_heads = max_heads
        self.total_heads = total_heads
        self.rows = rows
        self.dim = dim
        self._block_d = max(64, triton.next_power_of_2(dim))
        self.device = query.device
        self._functional = False

        self.runtime = runtime
        self._fused_launchers: dict[tuple[bool, bool], object] = {}
        from hyperflare_recipes.components.collectives import _sm_p2p_all_gather

        self._use_fused = bool(
            query.is_cuda
            and _sm_p2p_all_gather(runtime)
            and int(runtime.world_size) == 3
            and (dim * 2) % 16 == 0
        )
        self.output: torch.Tensor | None = output
        if self._use_fused:
            self.send = None
            self.received = None
            self.gather = None
            self._fused_handle = next(_FUSED_HANDLES)
            _FUSED_OWNERS[self._fused_handle] = self
            # Compile eagerly under session finalizer (and fallback before capture if session is None).
            if session is not None:
                register_finalizer(session, self._warmup_fused)
            else:
                self._warmup_fused()
            return
        if staging is not None:
            send_buf, rec_buf = staging
            if my_heads == max_heads:
                self.send = query
            else:
                if (
                    send_buf is None
                    or tuple(send_buf.shape) != (rows, max_heads, dim)
                    or send_buf.dtype != torch.bfloat16
                    or not send_buf.is_contiguous()
                    or send_buf.device != query.device
                ):
                    raise ValueError(
                        f"PreparedVariableHeadGather staging send must be contiguous BF16 "
                        f"({rows}, {max_heads}, {dim})"
                    )
                self.send = send_buf
            if (
                tuple(rec_buf.shape) != (3, rows, max_heads, dim)
                or rec_buf.dtype != torch.bfloat16
                or not rec_buf.is_contiguous()
                or rec_buf.device != query.device
            ):
                raise ValueError(
                    f"PreparedVariableHeadGather staging received must be contiguous BF16 "
                    f"(3, {rows}, {max_heads}, {dim})"
                )
            self.received = rec_buf
        else:
            self.send = (
                query
                if my_heads == max_heads
                else torch.zeros((rows, max_heads, dim), dtype=torch.bfloat16, device=query.device)
            )
            self.received = torch.zeros(
                (3, rows, max_heads, dim), dtype=torch.bfloat16, device=query.device
            )
        self.gather = PreparedAllGather(
            self.send,
            self.received,
            runtime=runtime,
            session=session,
            coordinator=coordinator,
            name=f"{name}.gather",
        )
        if session is not None and query.is_cuda:
            register_finalizer(session, self._warmup_triton)

    def _get_fused_launcher(self):
        if self._fused_launcher is None:
            from ._sm_p2p_cute import get_compiled_dcp3_var_q_gather

            with torch.cuda.device(self.device):
                self._fused_launcher = get_compiled_dcp3_var_q_gather(
                    rank=self.my_rank,
                    head_widths=self.head_widths,
                    dim=self.dim,
                    threads=int(getattr(self.runtime, "threads", 256)),
                    device_index=self.device.index or 0,
                )
        return self._fused_launcher

    def _warmup_fused(self) -> None:
        if self.device.type != "cuda":
            return
        self._get_fused_launcher()

    def _warmup_triton(self) -> None:
        if self.device.type != "cuda":
            return
        from ignition.preparation.triton import warmup_triton

        h0, h1, _ = self.head_widths
        rec = torch.empty((3, self.rows, self.max_heads, self.dim), dtype=torch.bfloat16, device=self.device)
        out = torch.empty((self.rows, self.total_heads, self.dim), dtype=torch.bfloat16, device=self.device)
        with torch.cuda.device(self.device):
            warmup_triton(
                _unpack_variable_q_kernel,
                (
                    rec,
                    out,
                    rec.stride(0),
                    rec.stride(1),
                    rec.stride(2),
                    out.stride(0),
                    out.stride(1),
                ),
                (self.rows, self.total_heads),
                H0=h0,
                H1=h1,
                DIM=self.dim,
                BLOCK_D=self._block_d,
                num_warps=4,
            )

    def functional(self, *, session):
        if self._functional:
            return self
        assert self.output is not None
        self.output_layout = (tuple(self.output.shape), tuple(self.output.stride()), self.output.dtype)
        self.output = None
        self.send = None
        self.received = None
        if self.gather is not None:
            self.gather.functional(session=session)
        self._functional = True
        return self

    def __call__(self, query: torch.Tensor) -> torch.Tensor:
        if self._use_fused:
            q_c = query if query.is_contiguous() else query.contiguous()
            output = (
                torch.empty_strided(
                    self.output_layout[0],
                    self.output_layout[1],
                    dtype=self.output_layout[2],
                    device=q_c.device,
                )
                if self.output is None
                else self.output
            )
            _dcp3_var_q_gather_op(q_c, output, self._fused_handle)
            return output
        if self.my_heads == self.max_heads:
            send = query.contiguous()
        else:
            send = (
                torch.zeros((self.rows, self.max_heads, self.dim), dtype=torch.bfloat16, device=query.device)
                if self.send is None
                else self.send
            )
            send[:, : self.my_heads, :].copy_(query)
        received = self.gather(send)
        output = (
            torch.empty_strided(
                self.output_layout[0],
                self.output_layout[1],
                dtype=self.output_layout[2],
                device=query.device,
            )
            if self.output is None
            else self.output
        )
        h0, h1, h2 = self.head_widths
        if query.is_cuda:
            _launch(
                _unpack_variable_q_kernel,
                (self.rows, self.total_heads),
                (
                    received,
                    output,
                    received.stride(0),
                    received.stride(1),
                    received.stride(2),
                    output.stride(0),
                    output.stride(1),
                ),
                H0=h0,
                H1=h1,
                DIM=self.dim,
                BLOCK_D=self._block_d,
                num_warps=4,
            )
        else:
            output[:, :h0, :].copy_(received[0, :, :h0, :])
            output[:, h0 : h0 + h1, :].copy_(received[1, :, :h1, :])
            output[:, h0 + h1 : h0 + h1 + h2, :].copy_(received[2, :, :h2, :])
        return output


class PreparedVariableLseReduceScatter:
    """Combine 3-rank partial attention by natural-log LSE for variable head widths ``(H0, H1, H2)`` over SM-P2P."""

    def __init__(
        self,
        partial: torch.Tensor,
        lse: torch.Tensor,
        output: torch.Tensor,
        *,
        head_widths: tuple[int, int, int],
        my_rank: int,
        runtime,
        session,
        coordinator,
        name: str,
        staging: tuple[torch.Tensor, torch.Tensor] | None = None,
        has_key_counts: bool = False,
        has_swa_counts: bool = False,
    ) -> None:
        from hyperflare_recipes.components.collectives import PreparedAllGather
        from ignition.preparation.tuning import register_finalizer

        if len(head_widths) != 3 or not 0 <= my_rank < 3:
            raise ValueError(
                f"PreparedVariableLseReduceScatter requires 3 head widths and rank in 0..2, got {head_widths!r}, {my_rank!r}"
            )
        widths = tuple(int(h) for h in head_widths)
        total_heads = sum(widths)
        rows, p_heads, dim = int(partial.shape[0]), int(partial.shape[1]), int(partial.shape[2])
        my_heads = widths[my_rank]
        if (
            partial.ndim != 3
            or partial.dtype != torch.bfloat16
            or p_heads != total_heads
            or dim & (dim - 1) != 0
            or tuple(lse.shape) != (rows, total_heads)
            or lse.dtype != torch.float32
            or tuple(output.shape) != (rows, my_heads, dim)
            or output.dtype != torch.bfloat16
            or lse.device != partial.device
            or output.device != partial.device
        ):
            raise ValueError(
                f"PreparedVariableLseReduceScatter requires BF16 partial [{rows}, {total_heads}, {dim}] (power-of-2 dim), "
                f"FP32 LSE [{rows}, {total_heads}], and BF16 output [{rows}, {my_heads}, {dim}] on one device"
            )
        self.head_widths = widths
        self.my_rank = int(my_rank)
        self.rows = rows
        self.total_heads = total_heads
        self.dim = dim
        self.device = partial.device
        self.has_key_counts = bool(has_key_counts)
        self.has_swa_counts = bool(has_swa_counts)
        if self.has_swa_counts and not self.has_key_counts:
            raise ValueError("has_swa_counts=True requires has_key_counts=True")
        self._layout = _variable_peer_layout(widths, my_rank)
        self.max_pack_heads = total_heads - min(widths)
        self.pack_heads = total_heads - my_heads
        self.width = variable_pack_width(widths, dim)
        self._lse_offset_f32 = (self.max_pack_heads * dim) // 2
        self._functional = False

        self.runtime = runtime
        self._fused_launchers: dict[tuple[bool, bool], object] = {}
        from hyperflare_recipes.components.collectives import _sm_p2p_all_gather

        self._use_fused = bool(
            partial.is_cuda
            and _sm_p2p_all_gather(runtime)
            and int(runtime.world_size) == 3
            and (dim * 2) % 16 == 0
        )
        self.output: torch.Tensor | None = output
        if self._use_fused:
            self.send = None
            self.received = None
            self.gather = None
            self._fused_handle = next(_FUSED_HANDLES)
            _FUSED_OWNERS[self._fused_handle] = self
            # Compile eagerly under session finalizer (and fallback before capture if session is None).
            if session is not None:
                register_finalizer(session, self._warmup_fused)
            else:
                self._warmup_fused()
            return
        if staging is not None:
            send_buf, rec_buf = staging
            if (
                tuple(send_buf.shape) != (rows, self.width)
                or send_buf.dtype != torch.bfloat16
                or not send_buf.is_contiguous()
                or send_buf.device != partial.device
                or tuple(rec_buf.shape) != (3, rows, self.width)
                or rec_buf.dtype != torch.bfloat16
                or not rec_buf.is_contiguous()
                or rec_buf.device != partial.device
            ):
                raise ValueError(
                    f"PreparedVariableLseReduceScatter staging must be contiguous BF16 "
                    f"send ({rows}, {self.width}) and received (3, {rows}, {self.width})"
                )
            self.send = send_buf
            self.received = rec_buf
        else:
            self.send = torch.zeros((rows, self.width), dtype=torch.bfloat16, device=partial.device)
            self.received = torch.zeros(
                (3, rows, self.width), dtype=torch.bfloat16, device=partial.device
            )
        self.gather = PreparedAllGather(
            self.send,
            self.received,
            runtime=runtime,
            session=session,
            coordinator=coordinator,
            name=f"{name}.gather",
        )
        if session is not None and partial.is_cuda:
            register_finalizer(session, self._warmup_triton)

    def _get_fused_launcher(
        self,
        *,
        has_key_counts: bool | None = None,
        has_swa_counts: bool | None = None,
    ):
        hk = self.has_key_counts if has_key_counts is None else bool(has_key_counts)
        hs = self.has_swa_counts if has_swa_counts is None else bool(has_swa_counts)
        if hs and not hk:
            raise ValueError("has_swa_counts=True requires has_key_counts=True")
        key = (hk, hs)
        launcher = self._fused_launchers.get(key)
        if launcher is None:
            from ._sm_p2p_cute import get_compiled_dcp3_var_lse_rs

            with torch.cuda.device(self.device):
                launcher = get_compiled_dcp3_var_lse_rs(
                    rank=self.my_rank,
                    head_widths=self.head_widths,
                    dim=self.dim,
                    threads=int(getattr(self.runtime, "threads", 256)),
                    device_index=self.device.index or 0,
                    has_key_counts=hk,
                    has_swa_counts=hs,
                )
            self._fused_launchers[key] = launcher
        return launcher

    def warmup_fused_variant(self, *, has_key_counts: bool = False, has_swa_counts: bool = False) -> None:
        if not self._use_fused or self.device.type != "cuda":
            return
        self._get_fused_launcher(has_key_counts=has_key_counts, has_swa_counts=has_swa_counts)

    def run_direct(
        self,
        partial: torch.Tensor,
        lse: torch.Tensor,
        output: torch.Tensor,
        *,
        sel_len: torch.Tensor | None = None,
        swa_len: torch.Tensor | None = None,
    ) -> None:
        """Run the fused SM-P2P LSE reduce-scatter directly on contiguous partial/lse buffers."""
        from hyperflare_recipes.components.collectives import _runtime_in_capture_context, enter_runtime_capture

        if not self._use_fused:
            raise RuntimeError("PreparedVariableLseReduceScatter.run_direct requires the fused SM-P2P path")
        if swa_len is not None and sel_len is None:
            raise ValueError("PreparedVariableLseReduceScatter.run_direct requires sel_len whenever swa_len is set")
        hk = sel_len is not None
        hs = swa_len is not None
        p_c = partial if partial.is_contiguous() else partial.contiguous()
        l_c = lse if lse.is_contiguous() else lse.contiguous()
        sel_ptr = 16
        swa_ptr = 16
        if hk:
            assert sel_len is not None
            sel_c = sel_len if (sel_len.dtype == torch.int32 and sel_len.is_contiguous()) else sel_len.to(torch.int32).contiguous()
            sel_ptr = sel_c.data_ptr()
        if hs:
            assert swa_len is not None
            swa_c = swa_len if (swa_len.dtype == torch.int32 and swa_len.is_contiguous()) else swa_len.to(torch.int32).contiguous()
            swa_ptr = swa_c.data_ptr()
        rt = self.runtime
        launcher = self._get_fused_launcher(has_key_counts=hk, has_swa_counts=hs)

        def _run():
            launcher(
                p_c.data_ptr(),
                l_c.data_ptr(),
                output.data_ptr(),
                rt._staging_ptrs,
                rt._signal_ptrs,
                rows=self.rows,
                shard_capacity=rt.shard_capacity,
                blocks=rt.blocks,
                sel_len_ptr=sel_ptr,
                swa_len_ptr=swa_ptr,
            )

        if (
            p_c.is_cuda
            and torch.cuda.is_current_stream_capturing()
            and callable(getattr(rt, "capture", None))
            and not _runtime_in_capture_context(rt)
        ):
            with enter_runtime_capture(rt, stream=torch.cuda.current_stream(p_c.device)):
                _run()
        else:
            _run()

    def _warmup_fused(self) -> None:
        if self.device.type != "cuda":
            return
        self._get_fused_launcher(has_key_counts=False, has_swa_counts=False)
        if self.has_key_counts:
            self._get_fused_launcher(has_key_counts=True, has_swa_counts=False)
        if self.has_swa_counts:
            self._get_fused_launcher(has_key_counts=True, has_swa_counts=True)

    def _warmup_triton(self) -> None:
        if self.device.type != "cuda":
            return
        from ignition.preparation.triton import warmup_triton

        ly = self._layout
        partial = torch.empty((self.rows, self.total_heads, self.dim), dtype=torch.bfloat16, device=self.device)
        lse = torch.empty((self.rows, self.total_heads), dtype=torch.float32, device=self.device)
        send = torch.empty((self.rows, self.width), dtype=torch.bfloat16, device=self.device)
        send_lse = send.view(torch.float32)[:, self._lse_offset_f32 :]
        rec = torch.empty((3, self.rows, self.width), dtype=torch.bfloat16, device=self.device)
        rec_lse = rec.view(torch.float32)[:, :, self._lse_offset_f32 :]
        out = torch.empty((self.rows, ly["my_heads"], self.dim), dtype=torch.bfloat16, device=self.device)
        with torch.cuda.device(self.device):
            warmup_triton(
                _pack_variable_lse_kernel,
                (
                    partial,
                    lse,
                    send,
                    send_lse,
                    partial.stride(0),
                    partial.stride(1),
                    lse.stride(0),
                    send.stride(0),
                    send_lse.stride(0),
                ),
                (self.rows, self.pack_heads),
                P0_OFFSET=ly["p0_offset"],
                P0_HEADS=ly["p0_heads"],
                P1_OFFSET=ly["p1_offset"],
                DIM=self.dim,
                num_warps=4,
            )
            warmup_triton(
                _merge_variable_lse_kernel,
                (
                    rec,
                    rec_lse,
                    partial,
                    lse,
                    out,
                    rec.stride(0),
                    rec.stride(1),
                    rec_lse.stride(0),
                    rec_lse.stride(1),
                    partial.stride(0),
                    partial.stride(1),
                    lse.stride(0),
                    out.stride(0),
                    out.stride(1),
                ),
                (self.rows, ly["my_heads"]),
                MY_OFFSET=ly["my_offset"],
                P0=ly["p0"],
                P1=ly["p1"],
                SRC0_SLOT=ly["src0_slot"],
                SRC1_SLOT=ly["src1_slot"],
                DIM=self.dim,
                num_warps=4,
            )

    def functional(self, *, session):
        if self._functional:
            return self
        assert self.output is not None
        self.output_layout = (tuple(self.output.shape), tuple(self.output.stride()), self.output.dtype)
        self.output = None
        self.send = None
        self.received = None
        if self.gather is not None:
            self.gather.functional(session=session)
        self._functional = True
        return self

    def __call__(self, partial: torch.Tensor, lse: torch.Tensor) -> torch.Tensor:
        if self._use_fused:
            p_c = partial if partial.is_contiguous() else partial.contiguous()
            l_c = lse if lse.is_contiguous() else lse.contiguous()
            output = (
                torch.empty_strided(
                    self.output_layout[0],
                    self.output_layout[1],
                    dtype=self.output_layout[2],
                    device=p_c.device,
                )
                if self.output is None
                else self.output
            )
            _dcp3_var_lse_rs_op(p_c, l_c, output, self._fused_handle)
            return output
        ly = self._layout
        send = (
            torch.zeros((self.rows, self.width), dtype=torch.bfloat16, device=partial.device)
            if self.send is None
            else self.send
        )
        send_lse = send.view(torch.float32)[:, self._lse_offset_f32 :]
        if partial.is_cuda:
            _launch(
                _pack_variable_lse_kernel,
                (self.rows, self.pack_heads),
                (
                    partial,
                    lse,
                    send,
                    send_lse,
                    partial.stride(0),
                    partial.stride(1),
                    lse.stride(0),
                    send.stride(0),
                    send_lse.stride(0),
                ),
                P0_OFFSET=ly["p0_offset"],
                P0_HEADS=ly["p0_heads"],
                P1_OFFSET=ly["p1_offset"],
                DIM=self.dim,
                num_warps=4,
            )
        else:
            p0_o, p0_h = ly["p0_offset"], ly["p0_heads"]
            p1_o, p1_h = ly["p1_offset"], ly["p1_heads"]
            send[:, : p0_h * self.dim].copy_(partial[:, p0_o : p0_o + p0_h, :].reshape(self.rows, -1))
            send[:, p0_h * self.dim : (p0_h + p1_h) * self.dim].copy_(
                partial[:, p1_o : p1_o + p1_h, :].reshape(self.rows, -1)
            )
            send_lse[:, :p0_h].copy_(lse[:, p0_o : p0_o + p0_h])
            send_lse[:, p0_h : p0_h + p1_h].copy_(lse[:, p1_o : p1_o + p1_h])

        received = self.gather(send)
        received_lse = received.view(torch.float32)[:, :, self._lse_offset_f32 :]
        output = (
            torch.empty_strided(
                self.output_layout[0],
                self.output_layout[1],
                dtype=self.output_layout[2],
                device=partial.device,
            )
            if self.output is None
            else self.output
        )
        if partial.is_cuda:
            _launch(
                _merge_variable_lse_kernel,
                (self.rows, ly["my_heads"]),
                (
                    received,
                    received_lse,
                    partial,
                    lse,
                    output,
                    received.stride(0),
                    received.stride(1),
                    received_lse.stride(0),
                    received_lse.stride(1),
                    partial.stride(0),
                    partial.stride(1),
                    lse.stride(0),
                    output.stride(0),
                    output.stride(1),
                ),
                MY_OFFSET=ly["my_offset"],
                P0=ly["p0"],
                P1=ly["p1"],
                SRC0_SLOT=ly["src0_slot"],
                SRC1_SLOT=ly["src1_slot"],
                DIM=self.dim,
                num_warps=4,
            )
        else:
            my_o, my_h = ly["my_offset"], ly["my_heads"]
            p0, p1 = ly["p0"], ly["p1"]
            s0, s1 = ly["src0_slot"], ly["src1_slot"]
            own_lse = lse[:, my_o : my_o + my_h]
            lse0 = received_lse[p0, :, s0 : s0 + my_h]
            lse1 = received_lse[p1, :, s1 : s1 + my_h]
            largest = torch.maximum(own_lse, torch.maximum(lse0, lse1))
            base = torch.where(largest > -float("inf"), largest, torch.zeros_like(largest))
            w_own = torch.exp(own_lse - base)
            w0 = torch.exp(lse0 - base)
            w1 = torch.exp(lse1 - base)
            total = w_own + w0 + w1
            v_own = partial[:, my_o : my_o + my_h, :].float()
            v0 = received[p0, :, s0 * self.dim : (s0 + my_h) * self.dim].reshape(self.rows, my_h, self.dim).float()
            v1 = received[p1, :, s1 * self.dim : (s1 + my_h) * self.dim].reshape(self.rows, my_h, self.dim).float()
            combined = (
                torch.where(w_own.unsqueeze(-1) > 0, w_own.unsqueeze(-1) * v_own, 0.0)
                + torch.where(w0.unsqueeze(-1) > 0, w0.unsqueeze(-1) * v0, 0.0)
                + torch.where(w1.unsqueeze(-1) > 0, w1.unsqueeze(-1) * v1, 0.0)
            )
            res = torch.where(total.unsqueeze(-1) > 0, combined / total.unsqueeze(-1), 0.0)
            output.copy_(res.to(output.dtype))
        return output
