import numpy as np
import torch.nn as nn
import math
import time
from abc import abstractmethod
from scipy.io import loadmat
from os.path import join
from .layout_encoder import LayoutTransformerEncoder, xf_convert_module_to_f16
import os
import torch
import safetensors
import copy
from diffusers.utils.constants import SAFETENSORS_WEIGHTS_NAME
from .nn import (
    conv_nd,
    linear,
    avg_pool_nd,
    zero_module,
    normalization,
    timestep_embedding,
)

class ADMMDenoiser(nn.Module):
    def __init__(
        self,
        in_channels: int = 256,
        out_channels: int = 256,
        kernel_size: int = 5

    ):
        """
        Args:

        """
        super(ADMMDenoiser, self).__init__()

        self.model_channels = in_channels
        time_embed_dim = 1024
        self.time_embed = nn.Sequential(
            linear(256, time_embed_dim),
            SiLU(),
            linear(time_embed_dim, time_embed_dim),
        )
        self.layout_encoder = LayoutTransformerEncoder(used_condition_types=['obj_class', 'obj_bbox', 'is_valid_obj'],
                layout_length=300,
                num_classes_for_layout_object=12,
                mask_size_for_layout_object=0,
                hidden_dim=256,
                output_dim=1024, # model_channels x 4
                num_layers=6,
                num_heads=8,
                use_final_ln=True,
                use_positional_embedding=False,
                resolution_to_attention=[12, 25, 50], #[ 8, 16, 32 ],
                use_key_padding_mask=False,
                use_3d_bbox=True)

        self.rho = nn.Parameter(torch.tensor([0.1]), requires_grad=True) #约束强度



        self.R_struct = RStructTransform(
            in_channels=256,
            hidden_channels=512
        )

        self.R_struct_inverse = RStructInverseTransform(
            in_channels=512,
            out_channels=256
        )

        self.gamma = nn.Parameter(torch.tensor(0.0))
        # self.gamma = torch.tensor(0.0) # ablation study for " gamma stay as 0 "
        self.out_layer = Out_Layer()

        #for making first fig, after that, you can note these codes.
        self.x_history = []  # 记录内部迭代的x
        self.z_history = []  # 记录内部迭代的z
        self.reset_history()

        # ============= Table 8 实验所需新增字段（不启用时全部空转）=============
        # enable_timing: 总开关，外部不传 --enable_timing 时为 False，
        #                所有 cuda.synchronize 和 perf_counter 调用都会跳过
        # use_sparse_ops: Table 8 中 "+ sparse ops" 行的开关
        self.enable_timing = False
        self.use_sparse_ops = False

        # 计时累计器（仅在 enable_timing=True 时被写入）
        self.z_update_time_ms = 0.0
        self.total_forward_time_ms = 0.0
        self.timing_count = 0
        # =====================================================================

    # for making first fig, after that, you can note these codes.
    def reset_history(self):
        """重置历史记录"""
        self.x_history = []
        self.z_history = []

    def forward(self, x, timesteps, sqrt_alpha_t=None, obj_class=None, obj_bbox=None, obj_mask=None, is_valid_obj=None, obj_name=None, last_scheduler_iter = False, **kwargs): #模型输入x：已经稀疏化后的图像（Fx） 所以这个模型本质上就是学会从Fx_gt到x_gt的映射，学会如何从稀疏到稠密。

        # for making first fig, after that, you can note these codes.
        # 只在最后一次外部迭代时记录（由外部控制）

        if last_scheduler_iter:
            self.reset_history()

        emb = self.time_embed(timestep_embedding(timesteps, self.model_channels))

        layout_outputs = self.layout_encoder(
            obj_class=obj_class,
            obj_bbox=obj_bbox,
            obj_mask=obj_mask,
            is_valid_obj=is_valid_obj,
            obj_name=obj_name
        )
        xf_proj, xf_out = layout_outputs["xf_proj"], layout_outputs["xf_out"]

        emb_combined = emb + xf_proj.to(emb)


        # 计算 α_t
        alpha_bar_t = sqrt_alpha_t ** 2  # α_t

        # ============= Table 8 计时：forward 总时间起点（条件执行）=============
        if self.enable_timing:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            forward_start = time.perf_counter()
        # =====================================================================

        h = x.type(torch.float32)

        # ========== ADMM初始化 ==========
        # x_0 初始化（第一个闭式解）
        x_0 = (2 * sqrt_alpha_t * h) / (2 * alpha_bar_t + self.rho)
        # x_0 (1,256,50,50)
        z = torch.zeros_like(x_0)  # 辅助变量
        u = torch.zeros_like(x_0)  # 拉格朗日乘子
        sparsity_list = []
        # ========== ADMM迭代 ==========
        for i in range(4):
            # 1. x-子问题：数据保真项更新（闭式解）
            # x^{k+1} = argmin_x 数据保真项 + (ρ/2)||x - z^k + u^k/ρ||²
            x_0 = (2 * sqrt_alpha_t * h - u + self.rho * z) / (2 * alpha_bar_t + self.rho) #1,256,50,50

            # 2. z-子问题：先验项更新（神经网络近似）
            # z^{k+1} = argmin_z 先验项(z) + (ρ/2)||x^{k+1} - z + u^k/ρ||²
            # 用神经网络近似这个优化问题
            v = x_0 + u / (self.rho + 1e-8)

            # ============= Table 8 计时：z-update 起点（条件执行）=============
            if self.enable_timing:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                z_start = time.perf_counter()
            # =================================================================


            # 闭式解：z = Rᵀ[soft_threshold(Rv, γ/ρ)]
            # 步骤1: R变换
            # ===== R_struct forward =====
            Rv = self.R_struct(v, emb_combined, layout_outputs)

            # ===== soft threshold =====
            w_sparse = torch.sign(Rv) * torch.clamp(
                torch.abs(Rv) - self.gamma,
                min=0
            )

            # ============= Table 8: sparse ops 开关（条件执行）=============
            # 启用时把 |w_sparse| < 1e-6 的位置显式置零并构造紧凑张量
            if self.use_sparse_ops:
                sparse_mask = (torch.abs(w_sparse) >= 1e-6)
                w_sparse = (w_sparse * sparse_mask).contiguous()
            # ================================================================

            # ===== inverse transform =====
            z = self.R_struct_inverse(w_sparse, emb_combined, layout_outputs) # 1, 256, 50, 50

            # ============= Table 8 计时：z-update 终点（条件执行）=============
            if self.enable_timing:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                self.z_update_time_ms += (time.perf_counter() - z_start) * 1000.0
            # =================================================================


            # 3. u-子问题：乘子更新
            # u^{k+1} = u^k + ρ(x^{k+1} - z^{k+1})
            u = u + self.rho * (x_0 - z)

            sparsity = (torch.abs(w_sparse) < 1e-6).float().mean().item()
            sparsity_list.append(sparsity)

            # for making first fig, after that, you can note these codes.
            # ==== 记录中间结果（只在需要记录时）====
            if last_scheduler_iter:
                # detach()并转移到CPU保存
                self.x_history.append(x_0.detach().cpu())
                self.z_history.append(z.detach().cpu())

        if len(sparsity_list) > 1:
            print(f"[Sparsity Convergence] {sparsity_list[0] * 100:.1f}% → {sparsity_list[-1] * 100:.1f}%")


        # ========== 最终输出 ==========
        # 经过ADMM迭代后的x_0估计
        final_x0 = x_0

        final_output = self.out_layer(final_x0)

        # ============= Table 8 计时：forward 总时间终点（条件执行）=============
        if self.enable_timing:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self.total_forward_time_ms += (time.perf_counter() - forward_start) * 1000.0
            self.timing_count += 1
        # =====================================================================

        return (final_output, list(self.x_history), list(self.z_history)) if last_scheduler_iter else final_output


    def save_pretrained(self, save_directory):
        if os.path.isfile(save_directory):
            print(f"Provided path ({save_directory}) should be a directory, not a file")
            return

        os.makedirs(save_directory, exist_ok=True)
        weights_name = SAFETENSORS_WEIGHTS_NAME
        safetensors.torch.save_file(self.state_dict(), os.path.join(save_directory, weights_name), metadata={"format": "pt"})
    # 跑test_bev_diffuser的时候就用这个，按照文件夹范式加载ckpt，训练时方便用下面的。
    def from_pretrained(self, pretrained_model_name_or_path, subfolder=None):
        weights_name = SAFETENSORS_WEIGHTS_NAME
        if os.path.isfile(pretrained_model_name_or_path):
            checkpoint_file = pretrained_model_name_or_path
        elif os.path.isdir(pretrained_model_name_or_path):
            if os.path.isfile(os.path.join(pretrained_model_name_or_path, weights_name)):
                checkpoint_file = os.path.join(pretrained_model_name_or_path, weights_name)
            elif subfolder is not None and os.path.isfile(
            os.path.join(pretrained_model_name_or_path, subfolder, weights_name)):
                checkpoint_file = os.path.join(pretrained_model_name_or_path, subfolder, weights_name)
        else:
            print(f"Error no file named {weights_name} found in directory {pretrained_model_name_or_path}.")
            return
        state_dict = safetensors.torch.load_file(checkpoint_file, device="cpu")
        try:
            self.load_state_dict(state_dict, strict=True)
            print('successfully load the entire model')
        except:
            print('not successfully load the entire model, try to load part of model')
            self.load_state_dict(state_dict, strict=False)

    # ============= Table 8 计时：辅助方法 =============
    def reset_timing(self):
        self.z_update_time_ms = 0.0
        self.total_forward_time_ms = 0.0
        self.timing_count = 0

    def get_avg_timing(self):
        if self.timing_count == 0:
            return 0.0, 0.0
        return (self.z_update_time_ms / self.timing_count,
                self.total_forward_time_ms / self.timing_count)
    # =====================================================





class SiLU(nn.Module):  # export-friendly version of SiLU()
    @staticmethod
    def forward(x):
        return x * torch.sigmoid(x)

class TimestepBlock(nn.Module):
    """
    Any module where forward() takes timestep embeddings as a second argument.
    """

    @abstractmethod
    def forward(self, dic):
        """
        Apply the module to `x` given `emb` timestep embeddings.
        """


class ResBlock(TimestepBlock):
    """
    A residual block that can optionally change the number of channels.

    :param channels: the number of input channels.
    :param emb_channels: the number of timestep embedding channels.
    :param dropout: the rate of dropout.
    :param out_channels: if specified, the number of out channels.
    :param use_conv: if True and out_channels is specified, use a spatial
        convolution instead of a smaller 1x1 convolution to change the
        channels in the skip connection.
    :param dims: determines if the signal is 1D, 2D, or 3D.
    :param use_checkpoint: if True, use gradient checkpointing on this module.
    :param up: if True, use this block for upsampling.
    :param down: if True, use this block for downsampling.
    """

    def __init__(
            self,
            channels,
            emb_channels,
            dropout,
            out_channels=None,
            use_conv=False,
            use_scale_shift_norm=False,
            dims=2,
            use_checkpoint=False,
    ):
        super().__init__()
        self.channels = channels
        self.emb_channels = emb_channels
        self.dropout = dropout
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.use_checkpoint = use_checkpoint
        self.use_scale_shift_norm = use_scale_shift_norm

        self.in_layers = nn.Sequential(
            normalization(channels),
            SiLU(),
            conv_nd(dims, channels, self.out_channels, 3, padding=1),
        )

        self.emb_layers = nn.Sequential(
            SiLU(),
            linear(
                emb_channels,
                2 * self.out_channels if use_scale_shift_norm else self.out_channels,
            ),
        )
        self.out_layers = nn.Sequential(
            normalization(self.out_channels),
            SiLU(),
            nn.Dropout(p=dropout),
            zero_module(
                conv_nd(dims, self.out_channels, self.out_channels, 3, padding=1)
            ),
        )



    def forward(self, x, emb):
        """
        Apply the block to a Tensor, conditioned on a timestep embedding.

        :param x: an [N x C x ...] Tensor of features.
        :param emb: an [N x emb_channels] Tensor of timestep embeddings.
        :return: an [N x C x ...] Tensor of outputs.
        """


        h = self.in_layers(x)
        emb_out = self.emb_layers(emb).type(h.dtype)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]

        out_norm, out_rest = self.out_layers[0], self.out_layers[1:]
        scale, shift = torch.chunk(emb_out, 2, dim=1)
        h = out_norm(h) * (1 + scale) + shift
        h = out_rest(h)

        out = x + h

        return out




class ObjectAwareCrossAttention(nn.Module):
    """
    An attention block that allows spatial positions to attend to each other.

    Originally ported from here, but adapted to the N-d case.
    https://github.com/hojonathanho/diffusion/blob/1e0dceb3b3495bbe19116a5e1b3596cd0706c543/diffusion_tf/models/unet.py#L66.
    """

    def __init__(
            self,
            channels, #256
            num_heads=1, #8
            num_head_channels=-1, #32
            use_checkpoint=False, #F
            encoder_channels=None, #256
            return_attention_embeddings=False, #F
            ds=None, #1
            resolution=None, #50
            type=None, #'input'
            use_positional_embedding=True, #T
            use_key_padding_mask=False, #F
            channels_scale_for_positional_embedding=1.0, #1
            norm_first=False, #F
    ):
        super().__init__()
        self.norm_for_obj_embedding=None
        self.norm_first = norm_first
        self.channels_scale_for_positional_embedding = channels_scale_for_positional_embedding
        self.use_key_padding_mask=use_key_padding_mask
        self.type = type
        self.ds = ds
        self.resolution = resolution
        self.return_attention_embeddings = return_attention_embeddings

        self.channels = channels
        if num_head_channels == -1:
            self.num_heads = num_heads
        else:
            assert (
                    channels % num_head_channels == 0
            ), f"q,k,v channels {channels} is not divisible by num_head_channels {num_head_channels}"
            self.num_heads = channels // num_head_channels

        self.use_positional_embedding = use_positional_embedding
        assert self.use_positional_embedding

        self.use_checkpoint = use_checkpoint

        self.qkv_projector = conv_nd(1, channels, 3 * channels, 1)
        self.norm_for_qkv = normalization(channels)

        if encoder_channels is not None: #256
            self.encoder_channels= encoder_channels
            self.layout_content_embedding_projector = conv_nd(1, encoder_channels, channels * 2, 1)
            self.layout_position_embedding_projector = conv_nd(1, encoder_channels, int(channels), 1)

            self.norm_for_obj_class_embedding = normalization(encoder_channels)
            self.norm_for_layout_positional_embedding = normalization(int(channels))
            self.norm_for_image_patch_positional_embedding = normalization(int(channels))

        self.proj_out = zero_module(conv_nd(1, channels, channels, 1))

    def forward(self, x, layout):
        '''
        :param x: (N, C, H, W)
        :param cond_kwargs['xf_out']: (N, C, L2)
        :return:
            extra_output: N x L2 x 3 x ds x ds
        '''

        cond_kwargs = layout


        b, c, *spatial = x.shape
        x = x.reshape(b, c, -1)  # N x C x (HxW)

        qkv = self.qkv_projector(self.norm_for_qkv(x))  # N x 3C x L1, 其中L1=H*W
        bs, C, L1, L2 = qkv.shape[0], self.channels, qkv.shape[2], cond_kwargs['obj_bbox_embedding'].shape[-1]

        # positional embedding for image patch

        image_patch_positional_embedding = self.layout_position_embedding_projector(
            cond_kwargs['image_patch_bbox_embedding_for_resolution{}'.format(self.resolution)]
        )  # N x C * channels_scale_for_positional_embedding x L1, 其中L1=H*W
        image_patch_positional_embedding = self.norm_for_image_patch_positional_embedding(image_patch_positional_embedding)  # (N, C * channels_scale_for_positional_embedding, L1)
        image_patch_positional_embedding = image_patch_positional_embedding.reshape(bs * self.num_heads, int(C * self.channels_scale_for_positional_embedding) // self.num_heads, L1)  # (N * num_heads, C * channels_scale_for_positional_embedding // num_heads, L1)

        # content embedding for image patch
        q_image_patch_content_embedding, k_image_patch_content_embedding, v_image_patch_content_embedding = qkv.split(C, dim=1)  # 3 x (N , C, L1)
        q_image_patch_content_embedding = q_image_patch_content_embedding.reshape(bs * self.num_heads, C // self.num_heads, L1)  # (N // num_heads, C // num_heads, L1)
        k_image_patch_content_embedding = k_image_patch_content_embedding.reshape(bs * self.num_heads, C // self.num_heads, L1)  # (N // num_heads, C // num_heads, L1)
        v_image_patch_content_embedding = v_image_patch_content_embedding.reshape(bs * self.num_heads, C // self.num_heads, L1)  # (N // num_heads, C // num_heads, L1)

        # embedding for image patch
        q_image_patch = torch.cat([q_image_patch_content_embedding, image_patch_positional_embedding], dim=1)  # (N // num_heads, (1+channels_scale_for_positional_embedding) * C // num_heads, L1)
        k_image_patch = torch.cat([k_image_patch_content_embedding, image_patch_positional_embedding], dim=1)  # (N // num_heads, (1+channels_scale_for_positional_embedding) * C // num_heads, L1)
        v_image_patch = v_image_patch_content_embedding  # (N // num_heads, C // num_heads, L1)

        # positional embedding for layout

        layout_positional_embedding = self.layout_position_embedding_projector(cond_kwargs['obj_bbox_embedding'])  # N x C*channels_scale_for_positional_embedding x L2
        layout_positional_embedding = self.norm_for_layout_positional_embedding(layout_positional_embedding)  # (N, C * channels_scale_for_positional_embedding, L2)
        layout_positional_embedding = layout_positional_embedding.reshape(bs * self.num_heads, int(C * self.channels_scale_for_positional_embedding) // self.num_heads, L2)  # (N // num_heads, channels_scale_for_positional_embedding * C // num_heads, L2)

        # content embedding for layout

        layout_content_embedding = (cond_kwargs['xf_out'] + self.norm_for_obj_class_embedding(cond_kwargs['obj_class_embedding'])) / 2
        k_layout_content_embedding, v_layout_content_embedding = self.layout_content_embedding_projector(layout_content_embedding).split(C, dim=1)  # 2 x (N x C x L2)
        k_layout_content_embedding = k_layout_content_embedding.reshape(bs * self.num_heads, C // self.num_heads, L2)  # (N // num_heads, C // num_heads, L2)
        v_layout_content_embedding = v_layout_content_embedding.reshape(bs * self.num_heads, C // self.num_heads, L2)  # (N // num_heads, C // num_heads, L2)

        # embedding for layout
        k_layout = torch.cat([k_layout_content_embedding, layout_positional_embedding], dim=1)  # (N // num_heads, (1+channels_scale_for_positional_embedding) * C // num_heads, L2)
        v_layout = v_layout_content_embedding  # (N // num_heads, C // num_heads, L2)

        #  mix embedding for cross attention
        k_mix = torch.cat([k_image_patch, k_layout], dim=2)  # (N // num_heads, (1+channels_scale_for_positional_embedding) * C // num_heads, L1+L2)
        v_mix = torch.cat([v_image_patch, v_layout], dim=2)  # (N // num_heads, 1 * C // num_heads, L1+L2)

        scale = 1 / math.sqrt(math.sqrt(int((1+self.channels_scale_for_positional_embedding) * C) // self.num_heads))
        attn_output_weights = torch.einsum(
            "bct,bcs->bts", q_image_patch * scale, k_mix * scale
        )  # More stable with f16 than dividing afterwards, (N x num_heads, L1, L1+L2)

        attn_output_weights = attn_output_weights.view(bs, self.num_heads, L1, L1 + L2)


        attn_output_weights = attn_output_weights.view(bs * self.num_heads, L1, L1 + L2)

        attn_output_weights = torch.softmax(attn_output_weights.float(), dim=-1).type(attn_output_weights.dtype)  # (N x num_heads, L1, L1+L2)

        attn_output = torch.einsum("bts,bcs->bct", attn_output_weights, v_mix)  # (N x num_heads, C // num_heads, L1)
        attn_output = attn_output.reshape(bs, C, L1)  # (N, C, L1)

        #
        h = self.proj_out(attn_output)

        output = (x + h).reshape(b, c, *spatial)


        return output


class Out_Layer(nn.Module):
    def __init__(self):
        super(Out_Layer,self).__init__()
        self.seq = nn.Sequential(
            normalization(256),
            SiLU(),
            zero_module(conv_nd(2, 256, 256, 3, padding=1)),
        )
    def forward(self, x):
        return self.seq(x)



class RStructTransform(nn.Module):
    def __init__(self, in_channels, hidden_channels):
        super().__init__()

        self.res1 = ResBlock(256, 1024, 0, out_channels=256, dims=2, use_checkpoint=False, use_scale_shift_norm=True, )
        self.res2 = ResBlock(256, 1024, 0, out_channels=256, dims=2, use_checkpoint=False, use_scale_shift_norm=True, )

        self.attn = ObjectAwareCrossAttention(256, use_checkpoint=False, num_heads=8, num_head_channels=32,
                                                    encoder_channels=256,
                                                    ds=1, resolution=50, type='input', use_positional_embedding=True,
                                                    use_key_padding_mask=False,
                                                    channels_scale_for_positional_embedding=1.0, norm_first=False, )



        self.proj = nn.Conv2d(in_channels, hidden_channels, 1)

    def forward(self, x, embed, cond):
        x = self.res1(x, embed)
        x = self.attn(x, cond)
        x = self.res2(x, embed)
        x = self.proj(x)
        return x

class RStructInverseTransform(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.proj = nn.Conv2d(in_channels, out_channels, 1)

        self.attn = ObjectAwareCrossAttention(256, use_checkpoint=False, num_heads=8, num_head_channels=32,
                                                    encoder_channels=256,
                                                    ds=1, resolution=50, type='input', use_positional_embedding=True,
                                                    use_key_padding_mask=False,
                                                    channels_scale_for_positional_embedding=1.0, norm_first=False, )

        self.res1 = ResBlock(256, 1024, 0, out_channels=256, dims=2, use_checkpoint=False, use_scale_shift_norm=True, )
        self.res2 = ResBlock(256, 1024, 0, out_channels=256, dims=2, use_checkpoint=False, use_scale_shift_norm=True, )

    def forward(self, x, embed, cond):
        x = self.proj(x)
        x = self.res2(x, embed)
        x = self.attn(x, cond)
        x = self.res1(x, embed)
        return x

