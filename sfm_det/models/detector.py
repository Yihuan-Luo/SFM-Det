"""Unified RGB-Infrared and RGB-only aerial object detector."""

from __future__ import annotations

from typing import Dict, Optional
import torch
import torch.nn as nn

from sfm_det.backbones import DualMobileMambaBackbone, ResNet18RGBBackbone
from sfm_det.config import SFMConfig
from sfm_det.modules import CCFF, FACA, MSMNet, RTDETRDeformableDecoder, SepDynamicDecoder


class SFMDetector(nn.Module):
    """Coordinated Scale and Frequency Modeling RGB-Infrared Aerial Object Detector.

    Pipeline:
      1. Dual MobileMamba streams -> {P_l^R, P_l^T}_{l=3..5} (or ResNet-18 for RGB-only).
      2. MSM-Net contextualization -> V_l = M_l(P_l^R), T_l = M_l(P_l^T).
      3. FACA frequency- and offset-conditioned fusion -> F_l = A_l(V_l, T_l; v_ir, gate_floor).
      4. CCFF top-down & bottom-up complementary fusion -> {G_l}_{l=3..5}.
      5. Separable dynamic (or RT-DETR deformable) decoder -> class logits & boxes.
    """

    def __init__(self, cfg: SFMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.rgb_only = cfg.backbone.rgb_only
        c_dim = cfg.backbone.proj_dim

        # 1. Backbone
        if self.rgb_only:
            self.backbone = ResNet18RGBBackbone(proj_dim=c_dim, pretrained=cfg.backbone.pretrained)
        else:
            self.backbone = DualMobileMambaBackbone(
                stage_channels=cfg.backbone.out_channels,
                proj_dim=c_dim,
                ir_init_from_rgb_mean=cfg.backbone.ir_init_from_rgb_mean,
                pretrained_path=cfg.backbone.pretrained_path,
            )

        # 2. MSM-Net per pyramid level
        if cfg.msm.enabled and not self.rgb_only:
            self.msm = nn.ModuleDict(
                {
                    str(lvl): MSMNet(
                        channels=cfg.msm.channels,
                        num_branches=cfg.msm.num_branches,
                        scale_factors=cfg.msm.scale_factors,
                        d_state=cfg.msm.d_state,
                        variant=cfg.msm.variant,
                    )
                    for lvl in (3, 4, 5)
                }
            )
        else:
            self.msm = None

        # 3. FACA per pyramid level (or level-wise concatenation control)
        if not self.rgb_only:
            fusion_mode = cfg.faca.fusion_mode if cfg.faca.enabled else "concat"
            self.faca = nn.ModuleDict(
                {
                    str(lvl): FACA(
                        channels=c_dim,
                        fusion_mode=fusion_mode,
                        descriptor_type=cfg.faca.descriptor_type,
                        num_dct_bases=cfg.faca.num_dct_bases,
                        dct_low_freqs=cfg.faca.dct_low_freqs,
                        dct_high_freqs=cfg.faca.dct_high_freqs,
                        max_offset_cells=cfg.faca.max_offset_cells,
                        lambda_vis=cfg.faca.lambda_vis,
                        lambda_ir=cfg.faca.lambda_ir,
                        kv_pool_stride=cfg.faca.kv_pool_stride,
                        gate_floor=cfg.faca.gate_floor,
                    )
                    for lvl in (3, 4, 5)
                }
            )
        else:
            self.faca = None

        # 4. CCFF cross-scale fusion
        self.ccff = CCFF(channels=cfg.ccff.channels, enabled=(cfg.ccff.enabled and not self.rgb_only))

        # 5. Query Decoder
        if cfg.decoder.decoder_type == "separable_dynamic":
            self.decoder = SepDynamicDecoder(
                num_queries=cfg.decoder.num_queries,
                num_layers=cfg.decoder.num_layers,
                hidden_dim=cfg.decoder.hidden_dim,
                num_heads=cfg.decoder.num_heads,
                ffn_dim=cfg.decoder.ffn_dim,
                window_size=cfg.decoder.window_size,
                num_classes=cfg.decoder.num_classes,
            )
        elif cfg.decoder.decoder_type == "rtdetr_deformable":
            self.decoder = RTDETRDeformableDecoder(
                num_queries=cfg.decoder.num_queries,
                num_layers=cfg.decoder.num_layers,
                hidden_dim=cfg.decoder.hidden_dim,
                num_heads=cfg.decoder.num_heads,
                ffn_dim=cfg.decoder.ffn_dim,
                num_classes=cfg.decoder.num_classes,
            )
        else:
            raise ValueError(f"Unknown decoder_type: {cfg.decoder.decoder_type}")

    def encode(
        self,
        img_rgb: torch.Tensor,
        img_ir: Optional[torch.Tensor] = None,
        v_ir: int = 1,
        gate_floor: Optional[float] = None,
    ) -> tuple[Dict[int, torch.Tensor], Dict[int, Dict[str, torch.Tensor]]]:
        """Run backbone, MSM-Net, FACA, and CCFF to obtain decoder pyramid {G_3, G_4, G_5}."""
        faca_aux: Dict[int, Dict[str, torch.Tensor]] = {}
        if self.rgb_only:
            pyramid = self.backbone(img_rgb)
            return pyramid, faca_aux

        if img_ir is None:
            img_ir = torch.zeros(
                img_rgb.shape[0], 1, img_rgb.shape[2], img_rgb.shape[3],
                device=img_rgb.device, dtype=img_rgb.dtype,
            )

        p_rgb, p_ir = self.backbone(img_rgb, img_ir)

        fused_levels: Dict[int, torch.Tensor] = {}
        for lvl in (3, 4, 5):
            v_l = self.msm[str(lvl)](p_rgb[lvl]) if self.msm is not None else p_rgb[lvl]
            t_l = self.msm[str(lvl)](p_ir[lvl]) if self.msm is not None else p_ir[lvl]
            f_l, aux_l = self.faca[str(lvl)](v_l, t_l, v_ir=v_ir, gate_floor=gate_floor)
            fused_levels[lvl] = f_l
            faca_aux[lvl] = aux_l

        g_pyramid = self.ccff(fused_levels)
        return g_pyramid, faca_aux

    def forward(
        self,
        img_rgb: torch.Tensor,
        img_ir: Optional[torch.Tensor] = None,
        v_ir: int = 1,
        gate_floor: Optional[float] = None,
    ) -> Dict[str, object]:
        g_pyramid, faca_aux = self.encode(img_rgb, img_ir, v_ir=v_ir, gate_floor=gate_floor)
        out = self.decoder(g_pyramid)
        out["faca_aux"] = faca_aux
        out["input_size"] = (img_rgb.shape[-2], img_rgb.shape[-1])  # (H, W)
        return out
