"""mLoRA attention factors, task initialization, and additive merging."""

import torch
import torch.nn as nn
from typing import Tuple
import math
from copy import deepcopy
from utils.mlora_initialization import (
    _generalized_p_basis,
    _legacy_whitened_basis,
    _nonwhite_p_basis,
)


class FrozenA_TrainableB(nn.Module):
    def __init__(
        self,
        dim_in: int,
        dim_out: int,
        r: int,
        A_init: torch.Tensor,
        B_init: torch.Tensor,
        device=None,
        dtype=None,
    ):
        super().__init__()
        assert A_init.shape == (r, dim_in)
        assert B_init.shape == (dim_out, r)
        self.dim_in = dim_in
        self.dim_out = dim_out
        self.r = r

        factory = dict(
            device=device if device is not None else A_init.device,
            dtype=dtype if dtype is not None else A_init.dtype,
        )
        self.A = nn.Linear(dim_in, r, bias=False, **factory)
        self.B = nn.Linear(r, dim_out, bias=False, **factory)

        with torch.no_grad():
            self.A.weight.copy_(A_init.to(self.A.weight.device, dtype=self.A.weight.dtype))
            self.B.weight.copy_(B_init.to(self.B.weight.device, dtype=self.B.weight.dtype))

        for p in self.A.parameters():
            p.requires_grad_(False)
        for p in self.B.parameters():
            p.requires_grad_(True)

    @property
    def A_weight(self):
        return self.A.weight

    @property
    def B_weight(self):
        return self.B.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.B(self.A(x))  # (..., dim)


def _split_qkv_weight(qkv: nn.Linear) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    W = qkv.weight
    C = W.shape[1]
    return W[:C, :], W[C : 2 * C, :], W[2 * C :, :]


def _merge_qkv_weight(qkv: nn.Linear, W_q: torch.Tensor, W_k: torch.Tensor, W_v: torch.Tensor):
    C = qkv.weight.shape[1]
    with torch.no_grad():
        qkv.weight[:C, :].copy_(W_q)
        qkv.weight[C : 2 * C, :].copy_(W_k)
        qkv.weight[2 * C :, :].copy_(W_v)


def _random_fixed_A_init(dim: int, r: int, device, dtype) -> torch.Tensor:
    M = torch.randn(dim, r, device=device, dtype=dtype)
    Q, _ = torch.linalg.qr(M, mode="reduced")
    return Q.T.contiguous()  # (r, dim)


def _zero_B_init(dim: int, r: int, device, dtype) -> torch.Tensor:
    return torch.zeros(dim, r, device=device, dtype=dtype)


def _energy_merge(
    W0: torch.Tensor,
    B_new: torch.Tensor,
    A_fixed: torch.Tensor,
    prev_matrix: torch.Tensor,
    cur_matrix: torch.Tensor,
    gamma: float,
    eps: float,
    out_type='merge',
    s_rank=None,
) -> torch.Tensor:
    """Return the legacy additive update, preserving the old call signature.

    Historical mLoRA forced ``s_rank = 0`` regardless of the supplied value.
    Thus neither covariance nor ``out_type`` attenuates the update. Keep that
    effective policy explicit
    enabling energy filtering is an algorithm change.
    """
    return B_new @ A_fixed


def drift_regularization(
    A_fixed: torch.Tensor,
    B_new: torch.Tensor,  ## A:r, D
    prev_matrix: torch.Tensor,
    cur_matrix: torch.Tensor,
    eps: float,
) -> torch.Tensor:

    device = B_new.device
    dtype = B_new.dtype
    r = A_fixed.shape[0]

    P_prev = prev_matrix.to(device=device, dtype=dtype)
    P_cur = cur_matrix.to(device=device, dtype=dtype)

    G_prev = A_fixed @ P_prev @ A_fixed.T
    G_cur = A_fixed @ P_cur @ A_fixed.T  ## r, r

    with torch.cuda.amp.autocast(enabled=False):
        mat = G_prev.float() + G_cur.float()
        I = torch.eye(mat.size(-1), device=mat.device, dtype=mat.dtype)
        mat = mat + (eps + 1e-5) * I
        inv_mat = torch.linalg.pinv(mat)
        loss = torch.trace(B_new @ (inv_mat @ G_prev.float()) @ B_new.T)

        return loss.to(G_prev.dtype)


class Attention_LoRA(nn.Module):
    """LoDA-compatible attention with per-task mLoRA initialization.

    The normal configuration trains B in S_lora and keeps A fixed. P_lora and
    the legacy experimental entry points remain for checkpoint compatibility.
    """

    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=False,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        r=64,
        n_tasks=10,
        eps=1e-12,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.dim = dim
        self.qkv_bias = qkv_bias
        self.rank = r
        self.p_rank = r
        self.n_tasks = n_tasks
        self.eps = float(eps)

        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.S_lora = nn.ModuleList([None for _ in range(n_tasks)])
        self.P_lora = nn.ModuleList([None for _ in range(n_tasks)])

        self.sigmoid = torch.nn.Sigmoid()

        self.n_cur_matrix = 0
        self.cur_matrix = torch.zeros(dim, dim)
        self.n_init_matrix = 0
        self.init_matrix = torch.zeros(dim, dim)
        self.cur_feats = []

        self.cur_output = torch.zeros(dim, dim)

        self.prev_matrix = torch.zeros(dim, dim)
        self.n_prev_tasks = 0
        self.prev_output = torch.zeros(dim, dim)
        self.cur_task = 0

        self.merge_gamma = 5.0
        self.lora_eps = 1e-5

        self.feature_list = []

        # adaptive s_rank settings; overwritten by _init_params(args) when provided
        self.adaptive_srank = 1
        self.min_s_rank = 8
        self.max_s_rank = max(1, self.rank - 1)
        self.srank_energy_threshold = 0.85
        self.srank_overlap_threshold = 0.30
        self.current_s_rank = self.rank
        self.current_p_rank = 0
        self.tau_e = 0.8

        self.pretrain_k = None
        self.U_w = None
        self.V_w = None

    def _init_params(self, args):

        self.args = args
        value = args.get('RRS')
        if value is None:
            self.RRS = True  # preserve legacy whitening initialization
        elif isinstance(value, bool):
            self.RRS = value
        elif str(value).lower() in ('true', '1', 'yes', 'on'):
            self.RRS = True
        elif str(value).lower() in ('false', '0', 'no', 'off'):
            self.RRS = False
        else:
            raise ValueError(f'Invalid RRS boolean: {value!r}')
        self.lora_eps = args["lora_eps"]
        self.tau_e = args["tau_e"]
        raw_s_rank = args.get("s_rank")
        self.s_rank = self.rank if raw_s_rank is None else int(raw_s_rank)
        self.slora_gamma = args["slora_gamma"]
        self.plora_gamma = args["plora_gamma"]
        self.merge_gamma = args["merge_gamma"]
        self.use_slora: bool = args["use_slora"]
        self.use_plora: bool = args["use_plora"]

        # =========================================================
        # Adaptive s_rank config
        # =========================================================
        # adaptive_srank=False 时，仍然使用原始固定 self.s_rank。
        # adaptive_srank=True 时，每层每个 task 根据 M_prev/M_cur 自动决定 s_rank。

        self.adaptive_srank = args["adaptive_srank"]
        self.min_s_rank = 8
        self.max_s_rank = self.rank
        self.srank_energy_threshold = float(args.get("srank_energy_threshold", 0.90))
        self.srank_overlap_threshold = float(args.get("srank_overlap_threshold", 0.30))
        self.current_s_rank = int(max(1, min(self.s_rank, self.rank)))
        self.current_p_rank = int(max(0, self.rank - self.current_s_rank))

        if self.use_slora and self.use_plora and args.get("avg", False):
            self.slora_gamma = self.slora_gamma * 0.5
            self.plora_gamma = self.plora_gamma * 0.5

        return

    def _build_pretrained_subspace(self, W0: torch.Tensor, k: int):
        """
        Extract top-k singular subspace of pretrained weight.
        Keep same device as W0.
        Also report ranks required for different energy preservation ratios.
        """

        device = W0.device

        W0 = W0.to(device=device, dtype=torch.float32)

        # SVD
        U, S, V = torch.svd_lowrank(W0, q=min(k + 200, min(W0.shape)))

        # ================================
        # Energy preservation rank analysis
        # ================================

        energy = S**2
        total_energy = energy.sum()

        cumulative_energy = torch.cumsum(energy, dim=0)

        ratios = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95]

        rank_dict = {}

        for ratio in ratios:
            threshold = ratio * total_energy

            rank = torch.searchsorted(cumulative_energy, threshold).item() + 1

            rank_dict[ratio] = rank

        # save statistics
        self.energy_rank = rank_dict

        # original top-k subspace
        self.U_w = U[:, :k].detach().to(device)
        self.V_w = V[:, :k].detach().to(device)

        self.pretrain_k = k

    def _acc_cov(self, x: torch.Tensor, which: str):
        xt = x.detach()
        B, N, C = xt.shape  ## B, 197, 768
        # self.feature_list.append(xt.cpu())
        X = xt.reshape(B * N, C)
        cov = X.T @ X
        if which == "clean":
            total = self.n_init_matrix * self.init_matrix + cov.cpu()
            self.n_init_matrix += B * N
            self.init_matrix = total / max(self.n_init_matrix, 1)
        elif which == 'cur':
            total = self.n_cur_matrix * self.cur_matrix + cov.cpu()
            self.n_cur_matrix += B * N
            self.cur_matrix = total / max(self.n_cur_matrix, 1)
        return

    def _class_wise_cov(self, targets: torch.Tensor):

        self.feature_list = []
        return

    def before_task(self, task: int):

        t = int(task)
        self.cur_task = t
        device = next(self.parameters()).device
        dtype = self.qkv.weight.dtype
        rs = self.rank
        rp = self.p_rank

        # init P_q / P_v
        A_rand_pq = _random_fixed_A_init(self.dim, rs, device, dtype)
        B_zero_pq = _zero_B_init(self.dim * 3, rs, device, dtype)
        self.S_lora[t] = FrozenA_TrainableB(
            self.dim, self.dim * 3, rs, A_rand_pq, B_zero_pq, device=device, dtype=dtype
        )

        A_rand_pq = _random_fixed_A_init(self.dim, rp, device, dtype)
        B_zero_pq = _zero_B_init(self.dim * 3, rp, device, dtype)
        self.P_lora[t] = FrozenA_TrainableB(
            self.dim, self.dim * 3, rp, A_rand_pq, B_zero_pq, device=device, dtype=dtype
        )

        # freeze backbone
        for p in self.qkv.parameters():
            p.requires_grad_(False)
        for p in self.proj.parameters():
            p.requires_grad_(False)

    def set_task_and_stage(self, task: int, layer_idx: int, stage: int = 0):

        self.cur_task = int(task)
        for p in self.qkv.parameters():
            p.requires_grad_(False)
        for p in self.proj.parameters():
            p.requires_grad_(False)

        ## detach previous loras
        for t in range(task):
            self.S_lora[t].A.weight.requires_grad_(False)
            self.S_lora[t].B.weight.requires_grad_(False)
            self.P_lora[t].A.weight.requires_grad_(False)
            self.P_lora[t].B.weight.requires_grad_(False)

        ## train A and B for the first task
        if task == 0:
            # self.S_lora[task].A.weight.requires_grad_(True)
            self.S_lora[task].B.weight.requires_grad_(True)
            self.S_lora[task].A.weight.requires_grad_(False)
            self.P_lora[task].A.weight.requires_grad_(False)
            self.P_lora[task].B.weight.requires_grad_(False)
        else:
            self.S_lora[task].A.weight.requires_grad_(False)
            self.S_lora[task].B.weight.requires_grad_(False)
            self.P_lora[task].A.weight.requires_grad_(False)
            self.P_lora[task].B.weight.requires_grad_(False)
            ## sequential tuning
            if not self.use_slora and not self.use_plora:
                self.S_lora[task].A.weight.requires_grad_(True)
                self.S_lora[task].B.weight.requires_grad_(True)
            ## ours
            else:
                if self.use_slora:
                    self.S_lora[task].B.weight.requires_grad_(True)
                if self.use_plora:
                    self.P_lora[task].B.weight.requires_grad_(True)

        return

    def after_task(self, task: int):

        t = int(task)
        device = next(self.parameters()).device
        dtype = self.qkv.weight.dtype

        def merge(W0, A, B, out_type: str = 'merge'):
            # Signature compatibility: the legacy merge is additive for all ranks.
            merge_s_rank = getattr(self, "current_s_rank", getattr(self, "s_rank", self.rank))
            W_merged = _energy_merge(
                W0,
                B,
                A,
                self.prev_matrix,
                self.cur_matrix,
                self.merge_gamma,
                self.eps,
                out_type=out_type,
                s_rank=merge_s_rank,
            )
            return (W0 + W_merged.clone()).contiguous()

        if self.use_slora or self.use_plora:
            slora_gamma = float(self.slora_gamma)

            if task == 0:
                W = merge(
                    self.qkv.weight,
                    self.S_lora[t].A_weight.detach(),
                    slora_gamma * self.S_lora[t].B_weight.detach(),
                    out_type='add',
                )
            elif task >= 1:
                W = merge(
                    self.qkv.weight,
                    self.S_lora[t].A_weight.detach(),
                    slora_gamma * self.S_lora[t].B_weight.detach(),
                    out_type='merge',
                )

            self.qkv.weight.data.copy_(W.to(device, dtype))
            self.S_lora[t].B.weight.zero_()
            self.S_lora[t].B.weight.requires_grad_(False)
            self.P_lora[t].B.weight.zero_()
            self.P_lora[t].B.weight.requires_grad_(False)

        return None

    def _contrib_from_units(self, x: torch.Tensor, t_idx: int) -> torch.Tensor:
        unit_S = self.S_lora[t_idx]
        unit_P = self.P_lora[t_idx]
        if not self.use_slora and not self.use_plora:
            x = unit_S(x)
        else:
            slora_gamma = float(self.slora_gamma)
            plora_gamma = float(self.plora_gamma)

            if t_idx == 0:
                x = slora_gamma * unit_S(x)
            else:
                x = slora_gamma * unit_S(x) + plora_gamma * unit_P(x)
        return x

    def _get_reg_loss(self, task):

        t = int(task)

        loss = drift_regularization(
            self.S_lora[t].A_weight.detach(),
            self.S_lora[t].B_weight.detach(),
            self.prev_matrix,
            self.cur_matrix,
            self.eps,
        )

        return loss

    def forward(
        self,
        x: torch.Tensor,
        task: int,
        register_hook: bool = False,
        get_feat: bool = False,
        get_cur_feat: bool = False,
    ):

        if get_cur_feat:
            self._acc_cov(x, which="cur")

        Bsz, N, C = x.shape
        qkv: torch.Tensor = self.qkv(x) + self._contrib_from_units(x, task)
        qkv: torch.Tensor = qkv.reshape(Bsz, N, 3, self.num_heads, C // self.num_heads).permute(
            2, 0, 3, 1, 4
        )

        q, k, v = qkv.unbind(0)
        x = torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.attn_drop.p if self.training else 0.0,
        )

        x = x.transpose(1, 2).reshape(Bsz, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)

        return x

    def _init_lora_weight(self, task, layer_idx: int = 0):
        """Initialize S_lora A; explicit basis recipes take precedence over RRS."""
        # Optional generalized-P initialization for *single-branch* mLoRA.
        # Unlike MoE2LoRA, this does not create or train a P-LoRA branch.
        p_init = str(self.args.get('mlora_p_init', self.args.get('sp40_p_init', 'legacy'))).lower()
        if p_init == 'generalized':
            ridge = float(
                self.args.get('mlora_init_ridge', self.args.get('sp40_init_ridge', 0.001))
            )
            basis = _generalized_p_basis(self.prev_matrix, self.cur_matrix, int(self.rank), ridge)
            with torch.no_grad():
                self.S_lora[task].A.weight.copy_(
                    (basis / math.sqrt(3.0)).to(
                        device=self.S_lora[task].A.weight.device,
                        dtype=self.S_lora[task].A.weight.dtype,
                    )
                )
            return
        nonwhite_modes = {
            'aligned_split',
            'share',
            'share_dual',
            'intersection',
            'equal_energy',
            'spectral_soft',
            'orthogonal_p',
            'share_small',
            'share_adaptive',
            'share_split',
            'dual_split',
            'output_drift',
            'drift_joint',
            'aligned_adaptive',
            'share_dual_protect',
            'equal_energy_adaptive',
            'orthogonal_dynamic',
            'spectral_tradeoff',
            'drift_adaptive',
            'intersection_dynamic',
        }
        if p_init in nonwhite_modes:
            ridge = float(
                self.args.get('mlora_init_ridge', self.args.get('sp40_init_ridge', 0.001))
            )
            basis = _nonwhite_p_basis(
                self.prev_matrix, self.cur_matrix, int(self.rank), p_init, ridge
            )
            with torch.no_grad():
                self.S_lora[task].A.weight.copy_(
                    (basis / math.sqrt(3.0)).to(
                        device=self.S_lora[task].A.weight.device,
                        dtype=self.S_lora[task].A.weight.dtype,
                    )
                )
            return
        if not getattr(self, 'RRS', True):
            # before_task already created random orthogonal A and zero B.
            # Match the whitening branch's A scale for a fair ablation.
            with torch.no_grad():
                self.S_lora[task].A.weight.div_(math.sqrt(3.0))
            return
        basis = _legacy_whitened_basis(
            self.prev_matrix,
            self.cur_matrix,
            int(self.rank),
            task,
            self.args.get('mlora_basis', 'whitened'),
        )
        # Preserve cast-before-scaling in the legacy mixed-precision path.
        weight = self.S_lora[task].A.weight
        with torch.no_grad():
            weight.copy_(basis.to(device=weight.device, dtype=weight.dtype) / math.sqrt(3.0))

    def _init_lora_weight2(self, task, layer_idx: int = 0):
        """Legacy rank-32 pretrained-subspace initializer (not the default)."""
        lora_init_scale = 3.0
        M_cur = self.cur_matrix
        M_prev = self.prev_matrix
        self.pretrain_k = 32
        rank = 32
        device = self.qkv.weight.device
        # Task 0: use total covariance top-rank directions.
        # =========================================================
        total_matrix = (M_cur + M_prev).to(device=device)
        if task == 0:
            s_rank = rank
            U, S, V = torch.svd_lowrank(total_matrix, q=rank + 10)
            self.S_lora[task].A.weight.data.copy_(
                U[:, :s_rank].T.to(
                    device=self.S_lora[task].A.weight.device, dtype=self.S_lora[task].A.weight.dtype
                )
                / math.sqrt(lora_init_scale)
            )
            return
        s_rank = 32

        # 3. Historical stable subspace
        # =========================================================
        k = 32
        if self.U_w is None or self.V_w is None:
            W0 = self.qkv.weight.detach()
            self._build_pretrained_subspace(W0, k)

        V_w = self.V_w.to(device=device, dtype=total_matrix.dtype)
        P_v = V_w @ V_w.T
        I = torch.eye(P_v.shape[0], device=device, dtype=total_matrix.dtype)
        total_matrix = (I - P_v) @ total_matrix
        U_cur, S_cur, V_cur = torch.svd_lowrank(total_matrix.to(torch.float32), q=rank + 10)
        A_init = U_cur[:, :s_rank]
        A_init = A_init.to(device=device, dtype=total_matrix.dtype)
        self.S_lora[task].A.weight.data.copy_(
            A_init.T.to(
                device=self.S_lora[task].A.weight.device, dtype=self.S_lora[task].A.weight.dtype
            )
            / math.sqrt(lora_init_scale)
        )

    def _process_feature_mat2(self):
        """Legacy task-mean accumulator; the default path uses the sum below."""
        # Keep the historical covariance as the mean over completed tasks.
        # The previous implementation accumulated task means directly,
        # causing the scale of prev_matrix to grow with the task count.
        if self.n_prev_tasks == 0:
            self.prev_matrix = self.cur_matrix.detach().clone()
        else:
            self.prev_matrix = (self.prev_matrix * self.n_prev_tasks + self.cur_matrix.detach()) / (
                self.n_prev_tasks + 1
            )
        self.n_prev_tasks += 1
        self.cur_matrix.zero_()
        self.n_cur_matrix = 0

        # Old accumulation method:
        # M_cur, M_prev = self.cur_matrix, self.prev_matrix
        # self.prev_matrix = self.prev_matrix + deepcopy(M_cur)
        # self.cur_matrix.zero_()
        # self.n_cur_matrix = 0

    def _process_feature_mat(self):
        """Accumulate moments without task-count normalization (legacy policy)."""

        M_cur, M_prev = self.cur_matrix, self.prev_matrix
        self.prev_matrix = self.prev_matrix + deepcopy(M_cur)

    def _compute_adaptive_s_rank(
        self,
        M_cur: torch.Tensor,
        M_prev: torch.Tensor,
        rank: int,
        min_s_rank: int = 0,
        max_s_rank: int = None,
        energy_threshold: float = 0.80,
        overlap_threshold: float = 0.30,
        eps: float = 1e-8,
    ):
        """
        自适应决定 s_rank:
        - 如果当前任务和历史任务重叠大，说明新任务依赖旧知识，多保留历史方向，s_rank 大
        - 如果当前任务和历史任务差异大，说明需要更多新方向，s_rank 小
        """

        if max_s_rank is None:
            max_s_rank = rank - 1

        max_s_rank = min(max_s_rank, rank - 1)
        min_s_rank = max(1, min_s_rank)

        device = M_cur.device
        dtype = M_cur.dtype

        M_cur = M_cur.to(device=device, dtype=torch.float32)
        M_prev = M_prev.to(device=device, dtype=torch.float32)

        # 数值稳定
        I = torch.eye(M_cur.size(0), device=device, dtype=torch.float32)
        M_cur = M_cur + eps * I
        M_prev = M_prev + eps * I

        # 1. 历史主子空间
        U_prev, S_prev, _ = torch.svd_lowrank(M_prev + M_cur, q=rank)
        U_prev = U_prev[:, :rank]
        S_prev = S_prev[:rank].clamp_min(eps)

        # 2. 历史能量累计比例
        energy_ratio = torch.cumsum(S_prev, dim=0) / S_prev.sum().clamp_min(eps)

        # 至少保留能解释 energy_threshold 历史能量的方向
        energy_s_rank = int((energy_ratio < energy_threshold).sum().item()) + 1

        # 3. 当前任务在历史方向上的投影能量
        cur_energy_on_prev = torch.diag(U_prev.T @ M_cur @ U_prev).clamp_min(0.0)

        cur_energy_total = torch.trace(M_cur).clamp_min(eps)
        overlap_ratio = cur_energy_on_prev / cur_energy_total

        # 当前任务明显依赖的历史方向数量
        overlap_s_rank = int((overlap_ratio > overlap_threshold / rank).sum().item())

        # 4. 综合决定
        adaptive_s_rank = max(energy_s_rank, overlap_s_rank)
        adaptive_s_rank = max(min_s_rank, min(adaptive_s_rank, max_s_rank))

        return adaptive_s_rank
