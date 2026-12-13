"""v5c：使用 T.exp2 的 v5 Online Softmax。"""

from .attn_v5 import BC_DEFAULT, INNER_STAGE, OUTER_STAGE, flash_attention_v5


def flash_attention_v5c(
    M: int,
    N: int,
    D: int,
    bc: int = BC_DEFAULT,
    outer_stage: int = OUTER_STAGE,
    inner_stage: int = INNER_STAGE,
):
    return flash_attention_v5(
        M, N, D, bc=bc, outer_stage=outer_stage, inner_stage=inner_stage, use_exp2=True
    )


flash_attention_v1 = flash_attention_v5c
