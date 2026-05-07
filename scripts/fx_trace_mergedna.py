# /// script
# requires-python = ">=3.13"
# dependencies = ["tabulate"]
# ///
"""Trace MergeDNA with torch.fx and inspect its graph against design intent.

Built from `tests/model_test.py::_build_model`. Plain `torch.fx.symbolic_trace`
fails on the encoder's `*B, S, _ = x.shape` unpacking (Proxy can't be iterated)
and on `sample_compression_target_l`'s `.item()` (data-dependent host sync). The
modern recommended path for tracing real-tensor graphs out of dynamic-Python code
is `torch.fx.experimental.proxy_tensor.make_fx`, which traces through an actual
eager run and gives back a `torch.fx.GraphModule` with a normal `.graph` we can
`print_tabular()` on (PyTorch docs §torch.fx).
"""

from __future__ import annotations

import torch
import torch.fx as fx
from mergedna.model import MergeDNA
from mergedna.nn.attention import BlockLocalSelfAttention, MultiHeadSelfAttention
from mergedna.nn.soft_merge import LocalSoftSTE, SoftBipartiteSTE
from mergedna.nn.transformer import (
    TransformerDecoder,
    TransformerDecoderLayer,
    TransformerEncoder,
    TransformerEncoderLayer,
)
from mergedna.utils import init_weights
from torch.fx.experimental.proxy_tensor import make_fx


def build_model(d_model: int = 64, num_heads: int = 4, *, window_size: int = 16) -> MergeDNA:
    grouping_dim = max(16, d_model // 4)
    model = MergeDNA(
        embedder=torch.nn.Embedding(4, d_model),
        local_encoder=TransformerEncoder(
            TransformerEncoderLayer(
                attention=BlockLocalSelfAttention(
                    MultiHeadSelfAttention(
                        qkv_proj=torch.nn.Linear(d_model, d_model * 3),
                        num_heads=num_heads,
                        out_proj=torch.nn.Linear(d_model, d_model),
                    ),
                    window_size=window_size,
                ),
                token_merger=LocalSoftSTE(window_size=window_size),
                mlp=torch.nn.Sequential(
                    torch.nn.RMSNorm(d_model),
                    torch.nn.Linear(d_model, d_model * 4),
                    torch.nn.GELU(),
                    torch.nn.Linear(d_model * 4, d_model),
                ),
                merge_proj=torch.nn.Linear(d_model, grouping_dim),
            ),
            num_layers=2,
        ),
        latent_encoder=TransformerEncoder(
            TransformerEncoderLayer(
                attention=MultiHeadSelfAttention(
                    qkv_proj=torch.nn.Linear(d_model, d_model * 3),
                    num_heads=num_heads,
                    out_proj=torch.nn.Linear(d_model, d_model),
                ),
                token_merger=SoftBipartiteSTE(),
                mlp=torch.nn.Sequential(
                    torch.nn.RMSNorm(d_model),
                    torch.nn.Linear(d_model, d_model * 4),
                    torch.nn.GELU(),
                    torch.nn.Linear(d_model * 4, d_model),
                ),
                merge_proj=torch.nn.Linear(d_model, grouping_dim),
            ),
            num_layers=2,
        ),
        latent_decoder=TransformerDecoder(
            TransformerDecoderLayer(
                attention=MultiHeadSelfAttention(
                    qkv_proj=torch.nn.Linear(d_model, d_model * 3),
                    num_heads=num_heads,
                    out_proj=torch.nn.Linear(d_model, d_model),
                ),
                mlp=torch.nn.Sequential(
                    torch.nn.RMSNorm(d_model),
                    torch.nn.Linear(d_model, d_model * 4),
                    torch.nn.GELU(),
                    torch.nn.Linear(d_model * 4, d_model),
                ),
            ),
            num_layers=2,
        ),
        local_decoder=TransformerDecoder(
            TransformerDecoderLayer(
                attention=BlockLocalSelfAttention(
                    MultiHeadSelfAttention(
                        qkv_proj=torch.nn.Linear(d_model, d_model * 3),
                        num_heads=num_heads,
                        out_proj=torch.nn.Linear(d_model, d_model),
                    ),
                    window_size=window_size,
                ),
                mlp=torch.nn.Sequential(
                    torch.nn.RMSNorm(d_model),
                    torch.nn.Linear(d_model, d_model * 4),
                    torch.nn.GELU(),
                    torch.nn.Linear(d_model * 4, d_model),
                ),
            ),
            num_layers=2,
        ),
        r_align=window_size,
    )
    init_weights(model)
    return model


def main() -> None:
    torch.manual_seed(0)
    model = build_model().eval()

    # Concrete schedule: 2 local layers, each reducing by 16 (=r_align). With N=64 this
    # yields L=64 - 2*16 = 32, divisible by window_size=16 so block-local attention is happy.
    r_schedule = [16, 16]

    # 1) Sanity: eager forward works.
    x = torch.randint(0, 4, (1, 64))
    with torch.no_grad():
        eager_out = model(x, r_schedule=r_schedule)
    print(f"eager forward: x={tuple(x.shape)} -> logits={tuple(eager_out.shape)}")

    # 2a) For documentation, demonstrate that plain symbolic_trace breaks here.
    print("\n--- attempt: torch.fx.symbolic_trace(forward, concrete_args=...) ---")
    try:
        fx.symbolic_trace(model, concrete_args={"mask": None, "r_schedule": r_schedule})
        print("  OK (unexpected)")
    except Exception as e:
        print(f"  expected failure: {type(e).__name__}: {str(e).splitlines()[0]}")
        print("  -> falls back to make_fx (real-tensor trace).")

    # 2b) make_fx traces a real eager call; dynamic shapes and item() resolve normally.
    print("\n--- make_fx(model.forward(x, r_schedule=[16,16])) ---")

    def fn(x_in: torch.Tensor) -> torch.Tensor:
        return model(x_in, r_schedule=r_schedule)

    # symbolic mode requires FakeTensors with a ShapeEnv for the .item() / dynamic-shape ops
    # to flow through as SymInts. allow_non_fake_inputs=True lets the eagerly-built model's
    # real parameters coexist with faked input tensors during tracing.
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    fake_mode = FakeTensorMode(allow_non_fake_inputs=True, shape_env=ShapeEnv())
    try:
        with fake_mode:
            traced: fx.GraphModule = make_fx(fn, tracing_mode="symbolic")(x)
    except Exception as e:
        print(f"FAILED: {type(e).__name__}: {e}")
        return

    # 3) graph.print_tabular(): the canonical FX dump. Full graph is 966 nodes, so
    #    we materialise a sub-Graph holding the first 30 + last 15 nodes and call
    #    print_tabular() on that. node_copy with an env mapping rewires args correctly.
    print("\n--- graph.print_tabular() (first 30 + last 15 nodes) ---")
    nodes = list(traced.graph.nodes)
    print(f"total nodes: {len(nodes)}")
    sliced = fx.Graph()
    env: dict[fx.Node, fx.Node] = {}
    for n in nodes[:30]:
        env[n] = sliced.node_copy(n, lambda nn: env[nn])
    for n in nodes[-15:]:
        # Some args may reference nodes from the elided middle; substitute a placeholder for those.
        def _arg_remap(orig: fx.Node) -> fx.Node:
            if orig in env:
                return env[orig]
            stub = sliced.create_node("placeholder", f"_elided_{orig.name}")
            env[orig] = stub
            return stub

        env[n] = sliced.node_copy(n, _arg_remap)
    sliced.print_tabular()

    # 4) Group nodes by op kind to give a structural fingerprint.
    print("\n--- node-op histogram ---")
    from collections import Counter

    op_counts: Counter[str] = Counter(n.op for n in nodes)
    for op, c in op_counts.most_common():
        print(f"  {op:20s} {c}")

    # 5) make_fx flattens call_module into its underlying aten ops, so there are no
    #    "call_module" nodes. Bucket aten ops by family so we can verify e.g. that
    #    embedding shows up exactly once, that there are 8 sdpa calls (2 local-enc + 2
    #    latent-enc + 2 latent-dec + 2 local-dec attention layers), etc.
    print("\n--- aten target histogram (top 25) ---")
    from collections import Counter as _Counter

    aten_targets = _Counter()
    for n in nodes:
        if n.op == "call_function":
            tgt = getattr(n.target, "_overloadpacket", n.target)
            aten_targets[str(tgt)] += 1
    for t, c in aten_targets.most_common(25):
        print(f"  {c:4d}  {t}")

    # 6) Witness architectural milestones: embedding, SDPA (when used), and the
    #    weighted-mean merge signature `S @ x` followed by clamp + div by `S @ sizes`.
    print("\n--- architectural-milestone nodes (embedding / sdpa) ---")
    landmarks = (
        "aten.embedding",
        "aten.scaled_dot_product_attention",
        "aten._scaled_dot_product",
    )
    for n in nodes:
        if n.op == "call_function":
            tgt = str(getattr(n.target, "_overloadpacket", n.target))
            if any(tgt.startswith(m) for m in landmarks):
                print(f"  {n.name:45s}  {tgt}")

    # 6b) `merge` (weighted_mean variant in TransformerEncoderLayer) is `S @ weighted` →
    #     clamp_min(tiny) → div. There is exactly one such merge per local-encoder layer
    #     that actually merges (we expect 2). Detect by looking for `clamp` paired with
    #     the dtype-aware tiny-value clamp_min that `merge.merge` does.
    print("\n--- merge.merge weighted_mean signatures (clamp_min(tiny) + div) ---")
    clamp_targets = [
        n
        for n in nodes
        if n.op == "call_function" and str(getattr(n.target, "_overloadpacket", n.target)) == "aten.clamp_min"
    ]
    print(f"  aten.clamp_min nodes: {len(clamp_targets)}")
    for n in clamp_targets[:8]:
        users = list(n.users)
        user_targets = [str(getattr(u.target, "_overloadpacket", u.target)) for u in users]
        print(f"    {n.name:25s}  args={n.args}  users={user_targets}")

    # 6c) `merge.unmerge` is `argmax(dim=-2) → unsqueeze → expand → gather`. The local-decoder's
    #     unmerge happens once at module entry (via TransformerDecoder, paper-faithful: layers
    #     run at the unmerged length N), so we expect exactly 1 such pattern in this trace
    #     (S_latent is None ⇒ no latent unmerge).
    print("\n--- candidate unmerge patterns (argmax(dim=-2) feeding gather via expand) ---")
    argmax_nodes = [
        n
        for n in nodes
        if n.op == "call_function"
        and str(getattr(n.target, "_overloadpacket", n.target)) == "aten.argmax"
        and len(n.args) >= 2
        and n.args[1] == -2
    ]
    print(f"  argmax(dim=-2) nodes: {len(argmax_nodes)}")
    for n in argmax_nodes:
        # Trace one hop forward to see if it feeds an unsqueeze→expand→gather.
        print(f"    {n.name:25s}  users={[u.name for u in n.users]}")

    # 7) Tied-head dump: build a Graph holding just the last 13 nodes and tabulate it.
    #    Should bottom out at F.linear(z, embedder.weight) — the head is now post-decoder layers
    #    (which themselves followed an entry-time unmerge in the local_decoder).
    print("\n--- last 13 nodes (writes the logits) ---")
    out_node = next(n for n in nodes if n.op == "output")
    tail = fx.Graph()
    tenv: dict[fx.Node, fx.Node] = {}

    def _tail_remap(orig: fx.Node) -> fx.Node:
        if orig in tenv:
            return tenv[orig]
        stub = tail.create_node("placeholder", f"_elided_{orig.name}")
        tenv[orig] = stub
        return stub

    for n in nodes[-13:]:
        tenv[n] = tail.node_copy(n, _tail_remap)
    tail.print_tabular()
    print(f"  output node directly returns: {out_node.args}")


if __name__ == "__main__":
    main()
