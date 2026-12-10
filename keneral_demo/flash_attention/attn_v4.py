from tvm.tirx import script as T

import attn_common

# attn_v4.py
import attn_common


class FlashAttnState(attn_common.FlashAttnState):
    def __init__(
        self,
        cfg,
        pool,
        qgmem,
        kgmem,
        vgmem,
        ogmem,
        warp_id,
        lane_id,
        outer_stage=attn_common.OUTER_STAGE,
        inner_stage=attn_common.INNER_STAGE,
    ):
        super().__init__(
            cfg,
            pool,
            qgmem,
            kgmem,
            vgmem,
            ogmem,
            warp_id,
            lane_id,
            outer_stage=outer_stage,
            inner_stage=inner_stage,
        )
        self.q_smem = pool.alloc([attn_common.CTA_ROWS, cfg.D], "float16")
