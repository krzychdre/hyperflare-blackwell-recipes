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

import contextlib
import itertools as _itertools
import weakref as _weakref

import torch
import triton
import triton.language as tl
from torch._guards import detect_fake_mode
from torch._subclasses.fake_tensor import is_fake
from torch._subclasses.functional_tensor import FunctionalTensor
from torch.fx.experimental.proxy_tensor import get_proxy_mode


def pack_width(world, heads, head_dim):
    """BF16 elements in one row's pack of `heads` total heads."""
    if (not all(type(n) is int and n > 0 for n in (world, heads, head_dim))
            or world < 2 or heads % world or head_dim % 2):
        raise ValueError("head packs require at least two equal positive head shards and a positive even head_dim")
    return (world - 1) * (heads // world) * (head_dim + 2)


@triton.jit
def _pack(Partial, Lse, Send, Rank, partial_row_stride: tl.int64, partial_head_stride: tl.int64,
          lse_row_stride: tl.int64, send_stride: tl.int64, WORLD: tl.constexpr, LOCAL: tl.constexpr,
          DIM: tl.constexpr, BLOCK_DIM: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1).to(tl.int64)
    head = tl.program_id(2).to(tl.int64)
    rank = tl.load(Rank).to(tl.int64)
    # Blocks follow rank order and skip this rank's own shard.
    target = block + (block >= rank).to(tl.int64)
    source = target * LOCAL + head
    slot = block * LOCAL + head
    columns = tl.arange(0, BLOCK_DIM).to(tl.int64)
    col_mask = columns < DIM
    values = tl.load(Partial + row * partial_row_stride + source * partial_head_stride + columns,
                     mask=col_mask, other=0.0, eviction_policy="evict_first")
    tl.store(Send + row * send_stride + slot * DIM + columns, values, mask=col_mask)
    # One mutable operand owns both regions, including the aligned FP32 tail.
    values_elems = tl.full((), (WORLD - 1) * LOCAL * DIM, tl.int64)
    lse_base = (Send + row * send_stride + values_elems).to(tl.pointer_type(tl.float32))
    lse = tl.load(Lse + row * lse_row_stride + source)
    tl.store(lse_base + slot, lse)


@triton.jit
def _merge(Received, Partial, Lse, Output, Rank, received_stride: tl.int64, pack_stride: tl.int64,
           partial_row_stride: tl.int64, partial_head_stride: tl.int64, lse_row_stride: tl.int64,
           output_row_stride: tl.int64, output_head_stride: tl.int64, WORLD: tl.constexpr,
           LOCAL: tl.constexpr, DIM: tl.constexpr, BLOCK_DIM: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    rank = tl.load(Rank).to(tl.int64)
    columns = tl.arange(0, BLOCK_DIM).to(tl.int64)
    col_mask = columns < DIM
    own = rank * LOCAL + head
    own_lse = tl.load(Lse + row * lse_row_stride + own)
    largest = own_lse
    values_elems = tl.full((), (WORLD - 1) * LOCAL * DIM, tl.int64)
    peers = ()
    for source in tl.static_range(WORLD):
        source_i64 = tl.full((), source, tl.int64)
        peer = source_i64 != rank
        block = rank - (rank > source_i64).to(tl.int64)
        slot = block * LOCAL + head
        peer_base = Received + row * received_stride + source_i64 * pack_stride
        peer_lse_base = (peer_base + values_elems).to(tl.pointer_type(tl.float32))
        lse = tl.load(peer_lse_base + slot, mask=peer, other=-float("inf"))
        largest = tl.maximum(largest, lse)
        peers += ((peer, lse, peer_base + slot * DIM),)
    # A head no rank attended anything for combines to zero.
    base = tl.where(largest > -float("inf"), largest, 0.0)
    weight = tl.exp(own_lse - base)
    total = weight
    values = tl.load(Partial + row * partial_row_stride + own * partial_head_stride + columns,
                     mask=col_mask, other=0.0, eviction_policy="evict_first")
    combined = tl.where(weight > 0, weight * values.to(tl.float32), 0.0)
    for source in tl.static_range(WORLD):
        peer, lse, peer_values = peers[source]
        weight = tl.exp(lse - base)
        values = tl.load(peer_values + columns, mask=peer & col_mask, other=0.0, eviction_policy="evict_first")
        total += weight
        combined += tl.where(weight > 0, weight * values.to(tl.float32), 0.0)
    # The largest finite contributor has weight one. Empty heads have zero numerator and denominator.
    result = combined / tl.maximum(total, 1.0, propagate_nan=tl.PropagateNan.ALL)
    tl.store(Output + row * output_row_stride + head * output_head_stride + columns,
             result.to(Output.dtype.element_ty), mask=col_mask)


def _unwrap_tensor(value):
    while isinstance(value, torch.Tensor):
        if isinstance(value, FunctionalTensor):
            value = value.elem
        elif torch._is_functional_tensor(value):
            torch._sync(value)
            value = torch._from_functional_tensor(value)
        elif torch._C._functorch.is_functorch_wrapped_tensor(value):
            value = torch._C._functorch.get_unwrapped(value)
        else:
            return value
    return value


def _launch_device_context(device, *tensors):
    if torch.compiler.is_dynamo_compiling():
        return torch.cuda.device(device)
    unwrapped = tuple(_unwrap_tensor(t) for t in tensors if isinstance(t, torch.Tensor))
    if (device.type != "cuda" or detect_fake_mode(unwrapped) is not None
            or any(is_fake(t) for t in unwrapped) or not torch.cuda.is_available()):
        return contextlib.nullcontext()
    return torch.cuda.device(device)


def _launch(kernel, grid, args, **meta):
    with _launch_device_context(args[0].device, *args):
        if torch.compiler.is_compiling() or get_proxy_mode() is not None or is_fake(_unwrap_tensor(args[0])):
            torch.library.wrap_triton(kernel)[grid](*args, **meta)
        else:
            kernel[grid](*args, **meta)


def _validate_inputs(partial, lse, rank, world):
    if (not isinstance(partial, torch.Tensor) or partial.layout != torch.strided or partial.ndim != 3
            or partial.dtype != torch.bfloat16 or not partial.is_cuda or partial.stride(2) != 1):
        raise ValueError("partial must be a BF16 CUDA tensor [rows, heads, dim] with unit inner stride")
    rows, heads, dim = partial.shape
    width = pack_width(world, heads, dim)
    row_stride, head_stride = partial.stride()[:2]
    if (row_stride < 0 or head_stride < 0 or (rows and head_stride < dim)
            or (rows > 1 and row_stride < (heads - 1) * head_stride + dim
                and (row_stride < dim or head_stride < (rows - 1) * row_stride + dim))):
        raise ValueError("partial requires disjoint rows and heads")
    if (not isinstance(lse, torch.Tensor) or lse.layout != torch.strided or lse.device != partial.device
            or lse.dtype != torch.float32 or lse.shape != (rows, heads) or lse.stride(1) != 1 or lse.stride(0) < 0):
        raise ValueError("lse must be FP32 [rows, heads] with unit inner stride on the partial device")
    if (not isinstance(rank, torch.Tensor) or rank.layout != torch.strided or rank.device != partial.device
            or rank.numel() != 1 or rank.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)):
        raise ValueError("rank must be a single integer on the partial device")
    return rows, heads // world, dim, width


def _validate_buffer(name, tensor, device, rows, width, *, writable):
    if (not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided or tensor.device != device
            or tensor.dtype != torch.bfloat16 or tensor.ndim != 2 or tensor.shape[0] < rows or tensor.shape[1] < width
            or tensor.stride(1) != 1 or tensor.stride(0) < 0
            or (rows > 1 and (tensor.stride(0) % 2 or (writable and tensor.stride(0) < width)))):
        raise ValueError(f"{name} requires BF16 rows of at least {width} contiguous elements with aligned row strides")


def _validate_output(output, device, rows, local, dim):
    if (not isinstance(output, torch.Tensor) or output.layout != torch.strided or output.device != device
            or output.dtype != torch.bfloat16 or output.shape != (rows, local, dim) or output.stride(2) != 1):
        raise ValueError("output requires disjoint BF16 rows and heads with unit inner stride on the partial device")
    row_stride, head_stride = output.stride()[:2]
    if (row_stride < 0 or head_stride < 0 or (rows and local > 1 and head_stride < dim)
            or (rows > 1 and row_stride < (local - 1) * head_stride + dim
                and (row_stride < dim or (local > 1 and head_stride < (rows - 1) * row_stride + dim)))):
        raise ValueError("output requires disjoint BF16 rows and heads with unit inner stride on the partial device")


def _byte_span(tensor):
    tensor = _unwrap_tensor(tensor)
    size = tensor.element_size()
    if is_fake(tensor) or tensor.is_meta:
        storage = tensor.untyped_storage()._cdata
        start = tensor.storage_offset() * size
    else:
        storage = None
        start = tensor.data_ptr()
    last = sum((n - 1) * stride for n, stride in zip(tensor.shape, tensor.stride()))
    return storage, start, start + (last + 1) * size


def _check_disjoint(destination, *inputs):
    if not destination.numel():
        return
    storage, start, end = _byte_span(destination)
    for tensor in inputs:
        if tensor.numel():
            other, lo, hi = _byte_span(tensor)
            if storage == other and start < hi and lo < end:
                raise ValueError("head exchange destination overlaps another operand")


def _validate_storage(destination: torch.Tensor, partial: torch.Tensor, lse: torch.Tensor,
                      rank: torch.Tensor, received: torch.Tensor | None) -> None:
    buffer = _unwrap_tensor(destination if received is None else received)
    if buffer.storage_offset() % 2 or (not is_fake(buffer) and not buffer.is_meta and buffer.data_ptr() % 4):
        raise ValueError("head pack FP32 tails require 4-byte alignment")
    if received is None:
        _check_disjoint(destination, partial, lse, rank)
    else:
        _check_disjoint(destination, partial, lse, rank, received)


# Addresses can change on graph reuse. Keep the check without declaring a second mutation of the destination.
_guard_storage = torch.library.custom_op("flare::head_exchange_guard_storage", _validate_storage, mutates_args=())
_guard_storage.register_fake(_validate_storage)
_guard_storage.register_effect(torch.library.EffectType.ORDERED)


def _check_storage(destination, partial, lse, rank, received):
    if torch.compiler.is_compiling() or get_proxy_mode() is not None:
        _guard_storage(destination, partial, lse, rank, received)
    else:
        _validate_storage(destination, partial, lse, rank, received)


def pack(partial, lse, send, rank, world):
    """Write every other rank's head shard of `partial` [rows, H, D] and `lse` [rows, H] into `send` [rows, width].

    `rank` is this rank as a one-element device tensor, so compiled forwards serve every rank.
    """
    rows, local, dim, width = _validate_inputs(partial, lse, rank, world)
    _validate_buffer("send", send, partial.device, rows, width, writable=True)
    _check_storage(send, partial, lse, rank, None)
    if rows == 0:
        return
    _launch(_pack, (rows, world - 1, local),
            (partial, lse, send, rank, partial.stride(0), partial.stride(1), lse.stride(0), send.stride(0)),
            WORLD=world, LOCAL=local, DIM=dim, BLOCK_DIM=triton.next_power_of_2(dim), num_warps=4)


def merge(received, partial, lse, output, rank, world):
    """Combine this rank's head shard into `output` [rows, H/W, D] from its own partial and the gathered packs."""
    rows, local, dim, width = _validate_inputs(partial, lse, rank, world)
    _validate_buffer("received", received, partial.device, rows, world * width, writable=False)
    _validate_output(output, partial.device, rows, local, dim)
    _check_storage(output, partial, lse, rank, received)
    if rows == 0:
        return
    _launch(_merge, (rows, local),
            (received, partial, lse, output, rank, received.stride(0), width, partial.stride(0), partial.stride(1),
             lse.stride(0), output.stride(0), output.stride(1)),
            WORLD=world, LOCAL=local, DIM=dim, BLOCK_DIM=triton.next_power_of_2(dim), num_warps=4)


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
    pack_width(world_size, heads, head_dim)
    if (type(max_rows) is not int or max_rows <= 0 or type(query_head_dim) is not int
            or query_head_dim <= 0 or head_dim % 8 or query_head_dim % 8):
        raise ValueError("head exchanges require positive capacity and positive head widths divisible by eight")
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

        self.is_lse_base_on_e = bool(is_lse_base_on_e)
        self.roce = _roce(runtime)
        if self.roce:
            if not self.is_lse_base_on_e:
                raise ValueError("RoCE head combination requires natural-log LSE (is_lse_base_on_e=True)")
            world = runtime.world_size
            rows, local, dim, width = _validate_inputs(partial, lse, rank, world)
            if not rows or not isinstance(staging, (tuple, list)) or len(staging) != 2:
                raise ValueError("RoCE head combination requires positive rows and send and receive staging")
            send, received = staging
            _validate_buffer("send", send, partial.device, rows, width, writable=True)
            _validate_buffer("received", received, partial.device, rows, world * width, writable=True)
            _validate_output(output, partial.device, rows, local, dim)
            if send.shape[1] != width or received.shape[1] != world * width:
                raise ValueError("RoCE staging must hold exactly one send pack and one received pack per rank")
            self.send, self.received = send[:rows], received[:rows]
            _validate_storage(self.send, partial, lse, rank, None)
            _validate_storage(output, partial, lse, rank, self.received)
            _check_disjoint(self.received, partial, lse, rank, self.send)
            _check_disjoint(output, self.send)
            self.output, self.rank, self.world = output, rank, world
            self.prepared_geometry = (rows, local * world, dim)
            self.gather = PreparedAllGather(self.send, self.received, runtime=runtime, session=session,
                                            coordinator=coordinator, name=f"{name}.gather")
            return
        # Partials and outputs have the channel's value width, which a latent query may exceed.
        if (not all(isinstance(t, torch.Tensor) for t in (partial, lse, output)) or partial.ndim != 3
                or partial.device != lse.device or partial.device != output.device):
            raise ValueError("PCIe head combination requires partial, lse and output on the same device")
        rows = partial.shape[0]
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
        if self.output is not None:
            self.output_layout = tuple(self.output.shape), tuple(self.output.stride()), self.output.dtype
            self.output = None
            if self.roce:
                self.send_layout = tuple(self.send.shape), tuple(self.send.stride()), self.send.dtype
                self.send = self.received = None
                self.gather.functional(session=session)
        return self

    def __call__(self, partial, lse):
        if self.roce:
            rows, local, dim, _ = _validate_inputs(partial, lse, self.rank, self.world)
            if (rows, local * self.world, dim) != self.prepared_geometry:
                raise ValueError("RoCE head combination inputs must match the prepared geometry")
            if self.send is not None:
                _check_storage(self.send, partial, lse, self.rank, None)
            if self.received is not None:
                _check_storage(self.received, partial, lse, self.rank, None)
            if self.output is not None and self.received is not None:
                _check_storage(self.output, partial, lse, self.rank, self.received)
            output = self.output
            if output is None:
                output = torch.empty_strided(
                    self.output_layout[0], self.output_layout[1],
                    dtype=self.output_layout[2], device=partial.device,
                )
            send = self.send
            if send is None:
                send = torch.empty_strided(
                    self.send_layout[0], self.send_layout[1],
                    dtype=self.send_layout[2], device=partial.device,
                )
            pack(partial, lse, send, self.rank, self.world)
            received = self.gather(send)
            merge(received, partial, lse, output, self.rank, self.world)
            return output
        output = self.output
        if output is None:
            output = torch.empty_strided(self.output_layout[0], self.output_layout[1], dtype=self.output_layout[2], device=partial.device)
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
        self._fused_launcher = None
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
