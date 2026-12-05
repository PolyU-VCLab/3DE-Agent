import torch
import torch.nn.functional as F
import os
from einops import rearrange, repeat
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
import deepspeed
import xformers.ops as xops

class GEGLU(nn.Module):
    def __init__(self, dim_in: int, dim_out: int):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, gate = self.proj(x).chunk(2, dim=-1)
        return x * F.gelu(gate)


class FeedForward(nn.Module):
    def __init__(
        self,
        dim: int,
        dim_out: int | None = None,
        mult: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        inner_dim = int(dim * mult)
        dim_out = dim_out or dim
        self.net = nn.Sequential(
            GEGLU(dim, inner_dim), nn.Dropout(dropout), nn.Linear(inner_dim, dim_out)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Attention(nn.Module):
    def __init__(
        self,
        query_dim: int,
        context_dim: int | None = None,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head
        inner_dim = dim_head * heads
        context_dim = context_dim or query_dim

        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, query_dim), nn.Dropout(dropout)
        )

    # flash attention
    # def forward(
    #     self, x: torch.Tensor, context: torch.Tensor | None = None
    # ) -> torch.Tensor:
    #     q = self.to_q(x)
    #     context = context if context is not None else x
    #     k = self.to_k(context)
    #     v = self.to_v(context)
    #     q, k, v = map(
    #         lambda t: rearrange(t, "b l (h d) -> b h l d", h=self.heads).contiguous(),
    #         (q, k, v),
    #     )
    #     # with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16): # liyi todo flashattn only support float16
    #     try:
    #         with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
    #             out = F.scaled_dot_product_attention(q, k, v)
    #     except Exception as e:
    #         print(f"FlashAttention not supported, using fallback: {e}")
    #         assert False

        # out = rearrange(out, "b h l d -> b l (h d)").contiguous()
        # out = self.to_out(out)
        # return out

    # xformers
    def forward(
        self, x: torch.Tensor, context: torch.Tensor | None = None
    ) -> torch.Tensor:
        q = self.to_q(x)
        context = context if context is not None else x
        k = self.to_k(context)
        v = self.to_v(context)
        if os.environ.get("SEVA_TRANSFORMER_SDPA", "0") == "1":
            # Native Flash-SDPA has no xFormers custom-autograd replay state,
            # so it is safe inside PyTorch non-reentrant checkpointing.
            q, k, v = map(
                lambda t: rearrange(t, "b l (h d) -> b h l d", h=self.heads).contiguous(),
                (q, k, v),
            )
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                out = F.scaled_dot_product_attention(q, k, v)
            out = rearrange(out, "b h l d -> b l (h d)").contiguous()
        else:
            q, k, v = map(
                lambda t: rearrange(t, "b l (h d) -> b l h d", h=self.heads).contiguous(),
                (q, k, v),
            )
            out = xops.memory_efficient_attention(q, k, v)
            out = rearrange(out, "b l h d -> b l (h d)").contiguous()
        out = self.to_out(out)
        return out

class TransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        d_head: int,
        context_dim: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.attn1 = Attention(
            query_dim=dim,
            context_dim=None,
            heads=n_heads,
            dim_head=d_head,
            dropout=dropout,
        )
        self.ff = FeedForward(dim, dropout=dropout)
        self.attn2 = Attention(
            query_dim=dim,
            context_dim=context_dim,
            heads=n_heads,
            dim_head=d_head,
            dropout=dropout,
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        x = self.attn1(self.norm1(x)) + x
        x = self.attn2(self.norm2(x), context=context) + x
        x = self.ff(self.norm3(x)) + x
        return x


class TransformerBlockTimeMix(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        d_head: int,
        context_dim: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        inner_dim = n_heads * d_head
        self.norm_in = nn.LayerNorm(dim)
        self.ff_in = FeedForward(dim, dim_out=inner_dim, dropout=dropout)
        self.attn1 = Attention(
            query_dim=inner_dim,
            context_dim=None,
            heads=n_heads,
            dim_head=d_head,
            dropout=dropout,
        )
        self.ff = FeedForward(inner_dim, dim_out=dim, dropout=dropout)
        self.attn2 = Attention(
            query_dim=inner_dim,
            context_dim=context_dim,
            heads=n_heads,
            dim_head=d_head,
            dropout=dropout,
        )
        self.norm1 = nn.LayerNorm(inner_dim)
        self.norm2 = nn.LayerNorm(inner_dim)
        self.norm3 = nn.LayerNorm(inner_dim)

    def prepare_temporal_input(self, x: torch.Tensor, num_frames: int) -> tuple[torch.Tensor, int]:
        """Move view/token reshaping outside the checkpointed temporal core."""
        _, spatial_tokens, _ = x.shape
        return rearrange(x, "(b t) s c -> (b s) t c", t=num_frames).contiguous(), spatial_tokens

    @staticmethod
    def restore_temporal_output(x: torch.Tensor, spatial_tokens: int) -> torch.Tensor:
        return rearrange(x, "(b s) t c -> (b t) s c", s=spatial_tokens).contiguous()

    def forward_core(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Pure temporal attention/FF core with a stable checkpoint contract."""
        x = self.ff_in(self.norm_in(x)) + x
        x = self.attn1(self.norm1(x), context=None) + x
        x = self.attn2(self.norm2(x), context=context) + x
        return self.ff(self.norm3(x))

    def forward(self, x: torch.Tensor, context: torch.Tensor, num_frames: int) -> torch.Tensor:
        x, spatial_tokens = self.prepare_temporal_input(x, num_frames)
        return self.restore_temporal_output(self.forward_core(x, context), spatial_tokens)


class SkipConnect(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(
        self, x_spatial: torch.Tensor, x_temporal: torch.Tensor
    ) -> torch.Tensor:
        return x_spatial + x_temporal


class MultiviewTransformer(nn.Module):
    def __init__(
        self,
        in_channels: int,
        n_heads: int,
        d_head: int,
        name: str,
        unflatten_names: list[str] = [],
        depth: int = 1,
        context_dim: int = 1024,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.name = name
        self.unflatten_names = unflatten_names

        inner_dim = n_heads * d_head
        self.norm = nn.GroupNorm(32, in_channels, eps=1e-6)
        self.proj_in = nn.Linear(in_channels, inner_dim)
        self.transformer_blocks = nn.ModuleList(
            [
                TransformerBlock(
                    inner_dim,
                    n_heads,
                    d_head,
                    context_dim=context_dim,
                    dropout=dropout,
                )
                for _ in range(depth)
            ]
        )
        self.proj_out = nn.Linear(inner_dim, in_channels)
        self.time_mixer = SkipConnect()
        self.time_mix_blocks = nn.ModuleList(
            [
                TransformerBlockTimeMix(
                    inner_dim,
                    n_heads,
                    d_head,
                    context_dim=context_dim,
                    dropout=dropout,
                )
                for _ in range(depth)
            ]
        )

    def forward(
        self, x: torch.Tensor, context: torch.Tensor, num_frames: int
    ) -> torch.Tensor:
        assert context.ndim == 3
        _, _, h, w = x.shape
        x_in = x

        time_context = context
        time_context_first_timestep = time_context[::num_frames]
        time_context = repeat(
            time_context_first_timestep, "b ... -> (b n) ...", n=h * w
        )

        if self.name in self.unflatten_names:
            context = context[::num_frames]

        x = self.norm(x)
        x = rearrange(x, "b c h w -> b (h w) c").contiguous()
        x = self.proj_in(x)

        for block, mix_block in zip(self.transformer_blocks, self.time_mix_blocks):
            checkpoint_debug = os.environ.get("SEVA_CHECKPOINT_DEBUG") == "1"
            # DDP reported a temporal-mixer parameter, but the replay unit
            # must own both the spatial and temporal branches: splitting them
            # creates nested/sibling checkpoint graphs for one transformer
            # depth.  Keep one explicit mode for this whole replay unit.
            checkpoint_reentrant = os.environ.get("SEVA_CHECKPOINT_REENTRANT") == "1"
            disable_transformer_checkpoint = os.environ.get(
                "SEVA_DISABLE_TRANSFORMER_CHECKPOINT", "0"
            ) == "1"

            def spatial_temporal_stage(
                stage_x,
                stage_context,
                stage_time_context,
                _block=block,
                _mix_block=mix_block,
            ):
                """One replay region per depth; do not nest sibling checks."""
                if self.name in self.unflatten_names:
                    stage_x = rearrange(
                        stage_x, "(b t) (h w) c -> b (t h w) c",
                        t=num_frames, h=h, w=w,
                    ).contiguous()
                stage_x = _block(stage_x, stage_context)
                if self.name in self.unflatten_names:
                    stage_x = rearrange(
                        stage_x, "b (t h w) c -> (b t) (h w) c",
                        t=num_frames, h=h, w=w,
                    ).contiguous()
                temporal_x, spatial_tokens = _mix_block.prepare_temporal_input(
                    stage_x, num_frames
                )
                temporal_x = _mix_block.forward_core(temporal_x, stage_time_context)
                temporal_x = _mix_block.restore_temporal_output(temporal_x, spatial_tokens)
                return self.time_mixer(x_spatial=stage_x, x_temporal=temporal_x)

            if disable_transformer_checkpoint:
                x = spatial_temporal_stage(x, context, time_context)
            else:
                # One closure owns all parameters of this depth exactly once.
                # This makes legacy reentrant checkpointing valid under DDP
                # when unused-parameter discovery is disabled; native
                # non-reentrant replay is incompatible with this AMP graph on
                # PyTorch 2.5 (it saves a different tensor count).
                x = torch.utils.checkpoint.checkpoint(
                    spatial_temporal_stage,
                    x,
                    context,
                    time_context,
                    use_reentrant=checkpoint_reentrant,
                    debug=checkpoint_debug and not checkpoint_reentrant,
                )

        x = self.proj_out(x)
        x = rearrange(x, "b (h w) c -> b c h w", h=h, w=w).contiguous()
        out = x + x_in
        return out


if __name__ == "__main__":
    import torch
    import torch.nn.functional as F
    from einops import rearrange, repeat
    from torch import nn
    from torch.nn.attention import SDPBackend, sdpa_kernel
    attn  = Attention(query_dim=1024, context_dim=1024, heads=16, dim_head=64, dropout=0.0).to(torch.bfloat16)
    x = torch.randn(1, 1024, 1024).to(torch.bfloat16)
    context = torch.randn(1, 2, 1024).to(torch.bfloat16)
    out = attn(x, context)
    print(out.shape)
