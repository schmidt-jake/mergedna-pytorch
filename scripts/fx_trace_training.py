# /// script
# requires-python = ">=3.13"
# dependencies = ["tabulate"]
# ///
"""Trace MergeDNA's training-pass methods + the joint loss with torch.fx, then
trace the joint forward+backward graph via aot_export_joint_simple.

Reuses the model builder from `fx_trace_mergedna.py`. All traces go through
`torch.fx.experimental.proxy_tensor.make_fx(tracing_mode="symbolic")` inside a
FakeTensorMode + ShapeEnv (same approach that worked for forward()), with the
data-dependent `sample_compression_target_l` monkey-patched to return a fixed int
so the trace doesn't choke on its `.item()` host sync.

The backward trace uses `torch._functorch.aot_autograd.aot_export_joint_simple`
to capture the joint forward+backward as a single FX GraphModule.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import contextmanager

import torch
import torch.fx as fx

sys.path.insert(0, "scratch")
from fx_trace_mergedna import build_model  # noqa: E402
from mergedna import sampling as _sampling  # noqa: E402
from mergedna.loss import MergeDNALoss  # noqa: E402


@contextmanager
def patched_sampling(target_l: int) -> Iterator[None]:
    """Replace `sample_compression_target_l` so the trace bypasses its `.item()` sync."""
    orig = _sampling.sample_compression_target_l

    def _stub(n: int, *, sigma_frac: float = 0.05, align: int = 1, device=None) -> int:
        # Round down to multiple of align, just like the real implementation does.
        return (target_l // align) * align if align > 1 else target_l

    _sampling.sample_compression_target_l = _stub
    try:
        yield
    finally:
        _sampling.sample_compression_target_l = orig


def make_tracer():
    """Return a (mode, ctx_factory) pair for symbolic make_fx tracing."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx as _make_fx
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    def trace(fn, args):
        fake_mode = FakeTensorMode(allow_non_fake_inputs=True, shape_env=ShapeEnv())
        with fake_mode:
            return _make_fx(fn, tracing_mode="symbolic")(*args)

    return trace


def _print_summary(label: str, gm: fx.GraphModule, *, n_head: int = 18, n_tail: int = 8) -> None:
    nodes = list(gm.graph.nodes)
    print(f"\n=== {label}: total nodes={len(nodes)} ===")
    # Compact head dump only — backward graphs return hundreds of grad tensors and the tail is
    # mostly trivial getitem/output noise that blows up the elision sub-Graph's column widths.
    sliced = fx.Graph()
    env: dict[fx.Node, fx.Node] = {}

    def remap(orig: fx.Node) -> fx.Node:
        if orig in env:
            return env[orig]
        stub = sliced.create_node("placeholder", f"_e_{orig.name}"[:30])
        env[orig] = stub
        return stub

    for n in nodes[:n_head]:
        env[n] = sliced.node_copy(n, remap)
    sliced.print_tabular()
    print(f"  ... (omitting middle + tail — total {len(nodes)} nodes)")

    from collections import Counter

    op_targets: Counter[str] = Counter()
    for n in nodes:
        if n.op == "call_function":
            op_targets[str(getattr(n.target, "_overloadpacket", n.target))] += 1
    print(f"--- {label}: top 12 aten targets ---")
    for t, c in op_targets.most_common(12):
        print(f"  {c:5d}  {t}")

    # Specific landmarks worth surfacing per training method. fwd_sdpa is a *prefix*
    # since we want to count the no-suffix forward call (`...flash_attention_for_cpu`)
    # without double-counting the `_backward` variant.
    landmarks = {
        "fwd: embedding": ("aten.embedding", "exact"),
        "fwd: sdpa": ("aten._scaled_dot_product_flash_attention_for_cpu", "exact"),
        "fwd: softmax": ("aten._softmax", "exact"),
        "fwd: log_softmax (CE)": ("aten._log_softmax", "exact"),
        "fwd: nll_loss": ("aten.nll_loss_forward", "exact"),
        "fwd: multinomial": ("aten.multinomial", "exact"),
        "fwd: argmax": ("aten.argmax", "exact"),
        "fwd: scatter_reduce": ("aten.scatter_reduce", "exact"),
        "fwd: clamp_min (merge tiny)": ("aten.clamp_min", "exact"),
        "fwd: where (mask sub)": ("aten.where", "exact"),
        "fwd: log": ("aten.log", "exact"),
        "bwd: embedding_dense_bwd": ("aten.embedding_dense_backward", "exact"),
        "bwd: sdpa_bwd": ("aten._scaled_dot_product_flash_attention_for_cpu_backward", "exact"),
        "bwd: softmax_bwd": ("aten._softmax_backward_data", "exact"),
        "bwd: log_softmax_bwd": ("aten._log_softmax_backward_data", "exact"),
        "bwd: nll_loss_bwd": ("aten.nll_loss_backward", "exact"),
    }
    bucket: dict[str, int] = {name: 0 for name in landmarks}
    for n in nodes:
        if n.op != "call_function":
            continue
        t = str(getattr(n.target, "_overloadpacket", n.target))
        for name, (target, _kind) in landmarks.items():
            if t == target:
                bucket[name] += 1
                break
    print(f"--- {label}: landmark ops ---")
    for name, c in bucket.items():
        if c > 0:
            print(f"  {c:5d}  {name}")


def main() -> None:
    torch.manual_seed(0)
    model = build_model().eval()

    B, N, D, V = 1, 64, 64, 4
    r_schedule = [16, 16]  # 2 local layers, each reducing 16; align=W=16; L = N - 32 = 32

    trace = make_tracer()

    # ---- Eager-prep: stage the inputs that downstream training methods need. ----
    x = torch.randint(0, V, (B, N))
    with torch.no_grad():
        z_embedded = model._embed(x)  # (B, N, D)
        # Pass 1 (training, eager): get z_after_local, local_sms, counts_at_L for downstream traces.
        _logits_p1, z_after_local, local_sms_eager, counts_at_L = model.mtr_pass(z_embedded, r_schedule=r_schedule)
        # Pass 2 eager: produces latent_sms with merge_tokens=True for downstream amtm trace.
        local_sms_det = [s.detach() for s in local_sms_eager]
        _logits_p2, latent_sms_eager = model.latent_mtr_pass(
            z_after_local.detach(), local_sms_det, counts_at_L.detach()
        )
    print(
        f"eager prep: z_embedded={tuple(z_embedded.shape)} z_after_local={tuple(z_after_local.shape)} "
        f"counts_at_L={tuple(counts_at_L.shape)} local_sms[0]={tuple(local_sms_eager[0].shape)} "
        f"latent_sms[0]={tuple(latent_sms_eager[0].shape)}"
    )

    # ---- 1) mtr_pass ----
    # Bypasses _embed (caller passes pre-embedded tensor) but exercises the whole local+latent
    # encoder + both decoders, with merging on in the local encoder. Per model.py:169-201.
    print("\n>>> tracing model.mtr_pass(z_embedded, r_schedule=[16,16])")
    try:

        def fn1(z: torch.Tensor) -> torch.Tensor:
            logits, z_after_local, _local_sms, _counts = model.mtr_pass(z, r_schedule=r_schedule)
            # mtr_pass returns a 4-tuple; make_fx handles only Tensor outputs cleanly, so we
            # return a single tensor. The internal local_sms / counts are still in the graph.
            return logits

        gm1 = trace(fn1, (z_embedded,))
        _print_summary("mtr_pass", gm1)
    except Exception as e:
        print(f"FAILED: {type(e).__name__}: {e}")

    # ---- 2) latent_mtr_pass ----
    # The caller is contractually responsible for detach()-ing inputs (per model.py:203-218)
    # to enforce the θ\{φ} contract — i.e. no gradient flows back into the local encoder.
    # We pass detached eager tensors; the trace shows latent merging on (merge_tokens=True).
    print("\n>>> tracing model.latent_mtr_pass(z_after_local, local_sms, counts_at_L)")
    try:

        def fn2(z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
            # local_sms is captured via closure as constants; would normally be inputs but
            # make_fx can't accept a list-of-tensors as a single arg cleanly.
            logits, _latent_sms = model.latent_mtr_pass(z, local_sms_det, c)
            return logits

        gm2 = trace(fn2, (z_after_local.detach(), counts_at_L.detach()))
        _print_summary("latent_mtr_pass", gm2)
    except Exception as e:
        print(f"FAILED: {type(e).__name__}: {e}")

    # ---- 3) amtm_pass ----
    # The mask-and-rerun path: builds an M_N base-level mask from pass-2 source matrices and
    # re-runs forward() with that mask injected at _embed. Per model.py:220-245.
    print("\n>>> tracing model.amtm_pass(x, local_sms, latent_sms, r_schedule=[16,16])")
    try:

        def fn3(x_in: torch.Tensor) -> torch.Tensor:
            logits, _mask_n = model.amtm_pass(
                x_in,
                local_sms_det,
                latent_sms_eager,
                mask_ratio=0.15,
                r_schedule=r_schedule,
            )
            return logits

        gm3 = trace(fn3, (x,))
        _print_summary("amtm_pass", gm3)
    except Exception as e:
        print(f"FAILED: {type(e).__name__}: {type(e).__name__}: {str(e).splitlines()[0][:200]}")

    # ---- 4) MergeDNALoss(x) joint loss ----
    # The full training step: 3 forward passes + 3 cross-entropies + λ-weighted sum.
    # We monkey-patch sample_compression_target_l so the .item() sync doesn't choke
    # the trace; we cannot pass r_schedule into MergeDNALoss because it's sampled internally.
    print("\n>>> tracing MergeDNALoss(model)(x)  [with sampling.sample_compression_target_l patched]")
    criterion = MergeDNALoss(model).eval()
    try:

        def fn4(x_in: torch.Tensor) -> torch.Tensor:
            return criterion(x_in)

        with patched_sampling(target_l=N - sum(r_schedule)):
            gm4 = trace(fn4, (x,))
        _print_summary("MergeDNALoss(x)", gm4)
    except Exception as e:
        print(f"FAILED: {type(e).__name__}: {str(e).splitlines()[0][:200]}")

    # ---- 5a) Joint forward+backward of mtr_pass via make_fx + autograd.grad ----
    # mtr_pass alone has no boolean-mask indexing, so backward traces cleanly under
    # symbolic make_fx. We extract gradients of a sum-loss wrt every model parameter
    # using torch.autograd.grad, which AOTAutograd traces through ProxyTorchDispatchMode
    # the same way make_fx does — gives a single GraphModule with both fwd and bwd.
    print("\n>>> tracing forward+backward of mtr_pass via make_fx + autograd.grad")
    try:
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx.experimental.proxy_tensor import make_fx as _make_fx
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        params = list(model.parameters())

        def fwd_bwd_mtr(z: torch.Tensor) -> tuple[torch.Tensor, ...]:
            logits, _zal, _lsm, _c = model.mtr_pass(z, r_schedule=r_schedule)
            loss = logits.sum()
            grads = torch.autograd.grad(loss, params, allow_unused=True, retain_graph=False, create_graph=False)
            # Replace any None grads (allow_unused) with a zero tensor so the FX graph has
            # tensor outputs only (None outputs confuse the tabular printer).
            return (loss,) + tuple(g if g is not None else torch.zeros(()) for g in grads)

        fake_mode = FakeTensorMode(allow_non_fake_inputs=True, shape_env=ShapeEnv())
        with fake_mode:
            gm5 = _make_fx(fwd_bwd_mtr, tracing_mode="symbolic")(z_embedded.requires_grad_(False))
        _print_summary("mtr_pass fwd+bwd (make_fx)", gm5, n_head=15, n_tail=20)
    except Exception as e:
        print(f"FAILED mtr_pass bwd: {type(e).__name__}: {str(e).splitlines()[0][:200]}")

    # ---- 5b) Joint forward+backward via aot_export_joint_simple ----
    # `aot_export_joint_simple` is the documented modern path for capturing forward AND
    # backward as a single FX GraphModule. Needs a FakeTensorMode wrap when the model's
    # parameters are real tensors (otherwise it asserts "convert all Tensors to FakeTensors").
    print("\n>>> tracing fwd+bwd of mtr_pass via aot_export_joint_simple")
    from torch._functorch.aot_autograd import aot_export_joint_simple
    from torch._subclasses.fake_tensor import FakeTensorMode as _FakeTensorMode

    class MtrWrap(torch.nn.Module):
        # aot_export_joint_simple needs a Module / callable returning a single Tensor (the loss).
        def __init__(self, m: torch.nn.Module, sched: list[int]) -> None:
            super().__init__()
            self.m = m
            self.sched = sched

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            logits, _zal, _lsm, _c = self.m.mtr_pass(z, r_schedule=self.sched)
            return logits.sum()

    try:
        wrapper = MtrWrap(model, r_schedule)
        joint_gm = aot_export_joint_simple(wrapper, (z_embedded,), trace_joint=True)
        _print_summary("mtr_pass joint fwd+bwd (aot_export_joint_simple)", joint_gm, n_head=20, n_tail=20)
    except Exception as e:
        print(f"FAILED aot_export_joint_simple: {type(e).__name__}: {str(e).splitlines()[0][:200]}")

    # ---- 6) Joint forward+backward of MergeDNALoss via make_fx + autograd.grad ----
    # The full training step's backward includes the AMTM term, which uses boolean-mask
    # indexing (logits[mask_n], targets[mask_n]). That triggers `aten.nonzero` whose
    # output shape is data-dependent; we enable capture_dynamic_output_shape_ops so
    # ProxyTorchDispatchMode lifts the resulting unbacked SymInt instead of erroring.
    print("\n>>> tracing forward+backward of MergeDNALoss via make_fx + autograd.grad")
    try:
        import torch._dynamo.config as _dynamo_config

        _dynamo_config.capture_dynamic_output_shape_ops = True

        from torch._subclasses.fake_tensor import FakeTensorMode as _FTM2
        from torch.fx.experimental.proxy_tensor import make_fx as _make_fx2
        from torch.fx.experimental.symbolic_shapes import ShapeEnv as _ShapeEnv2

        params_full = list(criterion.parameters())

        def fwd_bwd_loss(x_in: torch.Tensor) -> tuple[torch.Tensor, ...]:
            loss = criterion(x_in)
            grads = torch.autograd.grad(loss, params_full, allow_unused=True)
            return (loss,) + tuple(g if g is not None else torch.zeros(()) for g in grads)

        fake_mode = _FTM2(allow_non_fake_inputs=True, shape_env=_ShapeEnv2())
        with fake_mode, patched_sampling(target_l=N - sum(r_schedule)):
            gm6 = _make_fx2(fwd_bwd_loss, tracing_mode="symbolic")(x)
        _print_summary("MergeDNALoss fwd+bwd (make_fx)", gm6, n_head=15, n_tail=20)
    except Exception as e:
        print(f"FAILED MergeDNALoss bwd: {type(e).__name__}: {str(e).splitlines()[0][:200]}")


if __name__ == "__main__":
    main()
