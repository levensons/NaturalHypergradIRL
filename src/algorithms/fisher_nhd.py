import os
import time
from pathlib import Path
from typing import Literal
from tqdm import tqdm

import torch
from torch import nn

from src.algorithms.approximations import CBSCFD
from src.utils.policies import Policy
from src.utils.resources import ResourceMonitor
from src.utils.torch import flat_grad, num_params, assign_flat_gradients, to_device
from src.utils.trajectories import discount_weights


OPTIMIZERS = {
    "adam": torch.optim.Adam,
    "sgd": torch.optim.SGD,
    "adamw": torch.optim.AdamW,
    "rmsprop": torch.optim.RMSprop,
}


class _PolicyLogProb(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, state, action):
        log_prob = getattr(self.policy, "log_prob_for_vmap", self.policy.log_prob)
        return log_prob(state.unsqueeze(0), action.unsqueeze(0)).reshape(())


class FisherNHD:
    def __init__(
        self,
        reward: nn.Module,
        policy: Policy,
        gamma: float,
        alpha: float,
        beta: float,
        lr: float,
        fisher_reg: float,
        optimizer: str = "sgd",
        max_grad_norm: float | None = None,
        scheduler_gamma: float = 1.0,
        implementation: Literal["streaming", "materialized"] = "streaming",
        mode: Literal["explicit", "cg", "sketch", "identity"] = "explicit",
        cg_max_iters: int | None = None,
        cg_tol: float | None = None,
        sketch_size: int | None = None,
        sketch_decomposition: Literal["svd", "qr_svd"] = "svd",
        fisher_batch_size: int = 256,
        use_baseline: bool = True,
        use_vmap: bool = True,
    ):

        if mode not in {"explicit", "cg", "sketch", "identity"}:
            raise ValueError(f"Unknown Fisher solve mode: {mode}. Expected explicit, cg, sketch or identity.")

        if mode == "cg":
            if cg_max_iters is None or cg_max_iters <= 0:
                raise ValueError("cg_max_iters must be a positive integer when mode='cg'.")

            if cg_tol is None or cg_tol <= 0:
                raise ValueError("cg_tol must be positive when mode='cg'.")

        if mode == "sketch":
            if sketch_size is None or sketch_size <= 0:
                raise ValueError("sketch_size must be a positive integer when mode='sketch'.")

            if fisher_reg <= 0:
                raise ValueError("fisher_reg must be positive when mode='sketch'.")

            if sketch_decomposition not in {"svd", "qr_svd"}:
                raise ValueError(f"Unknown CBSCFD decomposition: {sketch_decomposition}.")

        if fisher_batch_size <= 0:
            raise ValueError(f"fisher_batch_size must be positive, got {fisher_batch_size}.")

        if fisher_reg < 0:
            raise ValueError(f"fisher_reg must be non-negative, got {fisher_reg}.")

        if beta < 0:
            raise ValueError(f"beta must be non-negative, got {beta}.")

        if alpha + beta <= 0:
            raise ValueError("alpha + beta must be positive.")

        if implementation not in {"streaming", "materialized"}:
            raise ValueError(f"Unknown Fisher implementation: {implementation}. Expected one of {'streaming', 'materialized'}.")

        if not isinstance(optimizer, str) or optimizer.lower() not in OPTIMIZERS:
            raise ValueError(f"Unknown reward optimizer {optimizer!r}. Expected one of {list(OPTIMIZERS)}.")
        
        self.reward = reward
        self.policy = policy
        self.fisher_reg = fisher_reg
        self.gamma = gamma
        self.alpha = alpha
        self.beta = beta
        self.max_grad_norm = max_grad_norm
        self.scheduler_gamma = scheduler_gamma
        self.mode = mode
        self.implementation = implementation
        self.cg_max_iters = cg_max_iters
        self.cg_tol = cg_tol
        self.sketch_size = sketch_size
        self.sketch_decomposition = sketch_decomposition
        self.fisher_batch_size = fisher_batch_size
        self.use_baseline = use_baseline
        self.use_vmap = use_vmap

        self.optimizer = OPTIMIZERS[optimizer.lower()](self.reward.parameters(), lr=lr)
        self.scheduler = torch.optim.lr_scheduler.ExponentialLR(self.optimizer, scheduler_gamma)

        self.raw_grad_norm = 0.0
        self.clipped_grad_norm = 0.0

        self.condition_numbers: dict[str, float | bool] = {}
        self.condition_time = 0.0

        # Hypergradient profiling
        self.hypergradient_time = 0.0
        self.hypergradient_start_rss_mb = 0.0
        self.hypergradient_peak_rss_mb = 0.0
        self.hypergradient_end_rss_mb = 0.0
        self.hypergradient_peak_rss_increase_mb = 0.0
        self.hypergradient_retained_rss_mb = 0.0
        self.hypergradient_released_from_peak_mb = 0.0

        # Outer gradient profiling
        self.outer_grad_time = 0.0
        self.outer_grad_start_rss_mb = 0.0
        self.outer_grad_peak_rss_mb = 0.0
        self.outer_grad_end_rss_mb = 0.0
        self.outer_grad_peak_rss_increase_mb = 0.0
        self.outer_grad_retained_rss_mb = 0.0
        self.outer_grad_released_from_peak_mb = 0.0

        # Fisher solve profiling
        self.fisher_solve_time = 0.0
        self.fisher_solve_start_rss_mb = 0.0
        self.fisher_solve_peak_rss_mb = 0.0
        self.fisher_solve_end_rss_mb = 0.0
        self.fisher_solve_peak_rss_increase_mb = 0.0
        self.fisher_solve_retained_rss_mb = 0.0
        self.fisher_solve_released_from_peak_mb = 0.0

        # Cross product profiling
        self.cross_product_time = 0.0
        self.cross_product_start_rss_mb = 0.0
        self.cross_product_peak_rss_mb = 0.0
        self.cross_product_end_rss_mb = 0.0
        self.cross_product_peak_rss_increase_mb = 0.0
        self.cross_product_retained_rss_mb = 0.0
        self.cross_product_released_from_peak_mb = 0.0

        # CG profiling
        self.cg_converged = False
        self.cg_iterations = 0
        self.cg_final_relative_residual = 0.0

        # Sketch profiling
        self.sketch_rows_processed = 0
        self.sketch_iteration_count = 0
        self.sketch_extend_count = 0
        self.sketch_svd_count = 0
        self.sketch_extend_time = 0.0
        self.sketch_svd_time = 0.0
        self.sketch_other_time = 0.0
        self.sketch_solve_time = 0.0
        self.sketch_total_time = 0.0
        self.sketch_mean_extend_time = 0.0
        self.sketch_mean_svd_time = 0.0
        self.sketch_mean_other_time = 0.0
        self.sketch_mean_other_per_iteration = 0.0
        self.sketch_svd_fraction = 0.0
        self.sketch_svd_peak_rss_increase_mb = 0.0
        self.sketch_qr_peak_rss_increase_mb = 0.0
        self.sketch_matmul_peak_rss_increase_mb = 0.0
        self.sketch_update_peak_rss_increase_mb = 0.0

    @property
    def device(self) -> torch.device:
        return next(self.reward.parameters()).device

    @property
    def lr(self) -> float:
        return float(self.optimizer.param_groups[0]["lr"])

    @property
    def reward_num_params(self) -> int:
        return num_params(self.reward)

    @property
    def policy_num_params(self) -> int:
        return num_params(self.policy)

    def _update_sketch_profiling(self, sketch: CBSCFD) -> None:
        if sketch.condition_numbers is not None:
            self.condition_numbers.update(sketch.condition_numbers)
            self.condition_time += sketch.condition_time
        stats = sketch.profiling

        self.sketch_rows_processed = stats["rows_processed"]
        self.sketch_iteration_count = stats["iteration_count"]
        self.sketch_extend_count = stats["extend_count"]
        self.sketch_svd_count = stats["svd_count"]
        self.sketch_extend_time = stats["extend_time"]
        self.sketch_svd_time = stats["svd_time"]
        self.sketch_other_time = stats["other_time"]
        self.sketch_solve_time = stats["solve_time"]
        self.sketch_total_time = stats["total_time"]
        self.sketch_mean_extend_time = stats["mean_extend_time"]
        self.sketch_mean_svd_time = stats["mean_svd_time"]
        self.sketch_mean_other_time = stats["mean_other_time"]
        self.sketch_mean_other_per_iteration = stats["mean_other_per_iteration"]
        self.sketch_svd_fraction = stats["svd_fraction"]
        self.sketch_svd_peak_rss_increase_mb = stats["svd_peak_rss_increase_mb"]
        self.sketch_qr_peak_rss_increase_mb = stats["qr_peak_rss_increase_mb"]
        self.sketch_matmul_peak_rss_increase_mb = stats["matmul_peak_rss_increase_mb"]
        self.sketch_update_peak_rss_increase_mb = stats["sketch_update_peak_rss_increase_mb"]

    def d_outer_d_policy(self, expert_trajs, verbose: bool = True) -> torch.Tensor:
        g = torch.zeros(self.policy_num_params, dtype=torch.float32, device=self.device)

        for traj in tqdm(expert_trajs, desc="Outer grad", leave=False, disable=not verbose):
            states = to_device(traj["states"], self.device)
            actions = to_device(traj["actions"], self.device)
            T = states.size(0)

            log_pi_a_s = self.policy.log_prob(states, actions)  # (T,)
            weights = discount_weights(T, self.gamma, self.device, log_pi_a_s.dtype) # (T,)
            sum_weighted_log_pi_a_s = torch.sum(weights * log_pi_a_s) # (1,)

            grad = torch.autograd.grad(
                sum_weighted_log_pi_a_s,
                self.policy.parameters(),
                retain_graph=False,
                create_graph=False,
            )
            grad = flat_grad(grad).detach() # (policy_dim,)

            g.add_(grad)

        g.div_(len(expert_trajs))
        g.neg_()
        return g

    def _weighted_score_matrix(self, trajs, verbose: bool = True) -> torch.Tensor:
        rows = []

        states_buffer = []
        actions_buffer = []
        weights_buffer = []
        buffer_size = 0

        def flush():
            nonlocal buffer_size

            batch_states = torch.cat(states_buffer, dim=0)
            batch_actions = torch.cat(actions_buffer, dim=0)
            batch_weights = torch.cat(weights_buffer, dim=0)

            grad_log_pi_a_s = self._grad_log_pi_a_s(batch_states, batch_actions)  # (B, policy_dim)

            with torch.no_grad():
                row_scale = torch.sqrt(((self.alpha + self.beta) / len(trajs)) * batch_weights)  # (B,)
                D_batch = (row_scale.reshape(-1, 1) * grad_log_pi_a_s)  # (B, policy_dim)

            rows.append(D_batch)

            states_buffer.clear()
            actions_buffer.clear()
            weights_buffer.clear()
            buffer_size = 0

        for traj in tqdm(trajs, desc="Weighted score matrix", leave=False, disable=not verbose):
            states = to_device(traj["states"], self.device)
            actions = to_device(traj["actions"], self.device)
            T = states.size(0)
            weights = discount_weights(T, self.gamma, self.device, torch.float32)

            start = 0
            while start < T:
                take = min(self.fisher_batch_size - buffer_size, T - start)

                states_buffer.append(states[start : start + take])
                actions_buffer.append(actions[start : start + take])
                weights_buffer.append(weights[start : start + take])

                buffer_size += take
                start += take

                if buffer_size == self.fisher_batch_size:
                    flush()

        if buffer_size > 0:
            flush()

        return torch.cat(rows, dim=0)

    def _grad_log_pi_a_s(self, states: torch.Tensor, actions: torch.Tensor, use_vmap: bool | None = None) -> torch.Tensor:
        """
        Per-transition scores in policy.parameters() order, shape (T, policy_dim)
        """
        if use_vmap is None:
            use_vmap = self.use_vmap

        if not use_vmap:
            log_pi_a_s = self.policy.log_prob(states, actions)
            grad_outputs = torch.eye(states.size(0), dtype=log_pi_a_s.dtype, device=log_pi_a_s.device)
            grads = torch.autograd.grad(
                log_pi_a_s,
                self.policy.parameters(),
                grad_outputs=grad_outputs,
                is_grads_batched=True,
            )
            return flat_grad(grads, flat_dim=1).detach()

        module = _PolicyLogProb(self.policy)
        params = {name: p.detach() for name, p in module.named_parameters()}
        buffers = dict(module.named_buffers())

        def log_prob_single(params, state, action):
            return torch.func.functional_call(module, (params, buffers), (state, action))

        grad_one = torch.func.grad(log_prob_single)
        grads = torch.func.vmap(grad_one, in_dims=(None, 0, 0))(params, states.detach(), actions.detach())
        return flat_grad(grads.values(), flat_dim=1).detach()

    def _jvp_grad_log_pi_a_s(self, states: torch.Tensor, actions: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """
        Compute J @ v, where J = d(log_pi_a_s)/d(theta), (T, policy_dim)
        """
        log_pi_a_s = self.policy.log_prob(states, actions)  # (T,)
        u = torch.zeros_like(log_pi_a_s, requires_grad=True)
        g = torch.autograd.grad(log_pi_a_s, self.policy.parameters(), grad_outputs=u, create_graph=True)
        g_flat = torch.cat([gi.reshape(-1) for gi in g])  # (policy_dim,)
        dot = g_flat @ v
        jv = torch.autograd.grad(dot, u)[0]
        return jv.detach()

    def _fisher_vector_product(self, trajs, v: torch.Tensor, verbose: bool = True, regularized: bool = True) -> torch.Tensor:
        v = v.detach()

        with torch.no_grad():
            out = self.fisher_reg * v if regularized else torch.zeros_like(v)

        states_buffer = []
        actions_buffer = []
        weights_buffer = []
        buffer_size = 0

        policy_params = list(self.policy.parameters())

        def flush():
            nonlocal buffer_size

            batch_states = torch.cat(states_buffer, dim=0)
            batch_actions = torch.cat(actions_buffer, dim=0)
            batch_weights = torch.cat(weights_buffer, dim=0)

            log_pi_a_s = self.policy.log_prob(batch_states, batch_actions)  # (B,)

            u = torch.zeros_like(log_pi_a_s, requires_grad=True)
            jt_u = torch.autograd.grad(
                outputs=log_pi_a_s,
                inputs=policy_params,
                grad_outputs=u,
                create_graph=True,
                retain_graph=True,
            )
            jt_u_flat = flat_grad(jt_u)  # (policy_dim,)

            scalar = torch.dot(jt_u_flat, v)
            jv = torch.autograd.grad(
                outputs=scalar,
                inputs=u,
                retain_graph=True,
                create_graph=False,
            )[0].detach()  # (B,)

            scaled_weights = (self.alpha + self.beta) * batch_weights / len(trajs)  # (B,)

            x = scaled_weights * jv  # (B,)
            jt_x = torch.autograd.grad(
                outputs=log_pi_a_s,
                inputs=policy_params,
                grad_outputs=x,
                retain_graph=False,
                create_graph=False,
            )
            jt_x_flat = flat_grad(jt_x).detach()  # (policy_dim,)

            with torch.no_grad():
                out.add_(jt_x_flat)

            states_buffer.clear()
            actions_buffer.clear()
            weights_buffer.clear()
            buffer_size = 0

        for traj in tqdm(trajs, desc="Fisher vector product", leave=False, disable=not verbose):
            states = to_device(traj["states"], self.device)
            actions = to_device(traj["actions"], self.device)
            T = states.size(0)
            weights = discount_weights(T, self.gamma, self.device, torch.float32)

            start = 0
            while start < T:
                take = min(self.fisher_batch_size - buffer_size, T - start)

                states_buffer.append(states[start : start + take])
                actions_buffer.append(actions[start : start + take])
                weights_buffer.append(weights[start : start + take])

                buffer_size += take
                start += take

                if buffer_size == self.fisher_batch_size:
                    flush()

        if buffer_size > 0:
            flush()

        return out

    @staticmethod
    def _power_iteration(matvec, v, max_iters, tol, *, shift=None) -> tuple[float, bool]:
        """Iterate on F or shift*I - F, always returning the Rayleigh quotient of F."""
        v = v / v.norm()
        for _ in range(max_iters):
            Fv = matvec(v)
            value = v.dot(Fv)
            if not torch.isfinite(value):
                raise FloatingPointError("Non-finite Fisher Rayleigh quotient.")
            residual = (Fv - value * v).norm()
            scale = value.abs() if shift is None else shift
            if residual <= tol * value.abs() + torch.finfo(v.dtype).eps * scale:
                return max(value.item(), 0.0), True
            w = Fv if shift is None else shift * v - Fv
            v = w / w.norm()
        return max(value.item(), 0.0), False

    def _fisher_condition_numbers(self, matvec, n_rows, reference, max_iters, tol) -> dict[str, float | bool]:
        if n_rows == 0 or max_iters <= 0 or not 0 < tol < 1:
            raise ValueError("Expected nonempty scores, max_iters > 0 and 0 < tol < 1.")

        generator = torch.Generator(device=reference.device).manual_seed(0)

        def random_vector():
            return torch.randn(self.policy_num_params, dtype=reference.dtype, device=reference.device, generator=generator)

        largest, converged = self._power_iteration(matvec, random_vector(), max_iters, tol)
        smallest = 0.0
        # D.T @ D is singular whenever D has fewer rows than columns.
        if n_rows >= self.policy_num_params and largest > 0:
            smallest, min_converged = self._power_iteration(
                matvec, random_vector(), max_iters, tol, shift=1.05 * largest,
            )
            converged = converged and min_converged
            if smallest <= torch.finfo(reference.dtype).eps * largest:
                smallest = 0.0

        reg = self.fisher_reg
        return {
            "fisher_lambda_max": largest,
            "fisher_lambda_min": smallest,
            "fisher_condition_number": largest / smallest if smallest else float("inf"),
            "regularized_fisher_condition_number": (largest + reg) / (smallest + reg) if smallest + reg else float("inf"),
            "converged": converged,
        }

    def fisher_condition_numbers_streaming(self, trajs, max_iters: int = 100, tol: float = 1e-5):
        """Estimate conditioning without forming D. Each iteration makes one pass over trajs."""
        def matvec(v):
            with torch.enable_grad():
                return self._fisher_vector_product(trajs, v, verbose=False, regularized=False)

        n_rows = sum(len(traj["states"]) for traj in trajs)
        return self._fisher_condition_numbers(matvec, n_rows, next(self.policy.parameters()), max_iters, tol)

    @torch.no_grad()
    def fisher_condition_numbers_materialized(self, D: torch.Tensor, max_iters: int = 100, tol: float = 1e-5):
        """Reuse weighted score rows D without forming F. Check converged before using estimates."""
        if D.ndim != 2 or D.shape[1] != self.policy_num_params:
            raise ValueError(f"Expected D with shape (n, {self.policy_num_params}).")
        return self._fisher_condition_numbers(lambda v: D.T @ (D @ v), D.shape[0], D, max_iters, tol)

    def explicit_fisher(self, trajs, verbose: bool = True) -> torch.Tensor:
        F = torch.zeros(self.policy_num_params, self.policy_num_params, dtype=torch.float32, device=self.device)

        states_buffer = []
        actions_buffer = []
        weights_buffer = []
        buffer_size = 0

        def flush():
            nonlocal buffer_size

            batch_states = torch.cat(states_buffer, dim=0)
            batch_actions = torch.cat(actions_buffer, dim=0)
            batch_weights = torch.cat(weights_buffer, dim=0)

            grad_log_pi_a_s = self._grad_log_pi_a_s(batch_states, batch_actions) # (B, policy_dim)
            scaled_weights = ((self.alpha + self.beta) * batch_weights / len(trajs)).reshape(-1, 1) # (B, 1)
            F.addmm_(grad_log_pi_a_s.T, grad_log_pi_a_s * scaled_weights) # (policy_dim, policy_dim)

            states_buffer.clear()
            actions_buffer.clear()
            weights_buffer.clear()
            buffer_size = 0

        for traj in tqdm(trajs, desc="Fisher", leave=False, disable=not verbose):
            states = to_device(traj["states"], self.device)
            actions = to_device(traj["actions"], self.device)
            T = states.size(0)
            weights = discount_weights(T, self.gamma, self.device, torch.float32)

            start = 0
            while start < T:
                take = min(self.fisher_batch_size - buffer_size, T - start)

                states_buffer.append(states[start : start + take])
                actions_buffer.append(actions[start : start + take])
                weights_buffer.append(weights[start : start + take])

                buffer_size += take
                start += take

                if buffer_size == self.fisher_batch_size:
                    flush()

        if buffer_size > 0:
            flush()

        return F

    def _centered_prefixes(self, trajs, v: torch.Tensor) -> torch.Tensor:
        n = len(trajs)
        if n < 2:
            raise ValueError("The baseline requires at least two agent trajectories.")

        increments = []
        for traj in trajs:
            states = to_device(traj["states"], self.device)
            actions = to_device(traj["actions"], self.device)
            increments.append(self._jvp_grad_log_pi_a_s(states, actions, v))
        
        prefixes = torch.nn.utils.rnn.pad_sequence(increments, batch_first=True).cumsum(dim=1)
        prefixes = n / (n - 1) * (prefixes - prefixes.mean(dim=0, keepdim=True)) # (N, T)
        return prefixes

    def d_inner_d_cross_vec_product(self, trajs, v: torch.Tensor, use_baseline: bool = False, verbose: bool = True) -> torch.Tensor:
        """
        Compute (d_L_inner / d_phi d_theta) @ v
        without forming the mixed-derivative matrix.
        """

        if v.numel() != self.policy_num_params:
            raise ValueError(f"`v` must have shape ({self.policy_num_params},), got {tuple(v.shape)}.")

        out = torch.zeros(self.reward_num_params, dtype=torch.float32, device=self.device)

        if use_baseline:
            prefixes = self._centered_prefixes(trajs, v)
        else:
            prefixes = None

        for i, traj in enumerate(tqdm(trajs, desc="Cross vec product", leave=False, disable=not verbose)):
            states = to_device(traj["states"], self.device)
            actions = to_device(traj["actions"], self.device)
            T = states.size(0)
            weights = discount_weights(T, self.gamma, self.device, torch.float32)

            if use_baseline:
                prefix_sum_jv = prefixes[i, :T]
            else:
                jv = self._jvp_grad_log_pi_a_s(states, actions, v).detach()
                prefix_sum_jv = torch.cumsum(jv, dim=0)

            rewards = self.reward(states, actions) # (T,)

            scalar = torch.sum(rewards * weights * prefix_sum_jv)

            grads = torch.autograd.grad(
                scalar,
                self.reward.parameters(),
                retain_graph=False,
                create_graph=False,
            )
            grads = flat_grad(grads).detach()

            out.add_(grads)

        out.div_(len(trajs))
        out.neg_()
        return out

    # STREAMING VERSIONS

    def fisher_solve_explicit_fisher_streaming(self, agent_trajs, g: torch.Tensor, verbose: bool = True) -> torch.Tensor:
        fisher = self.explicit_fisher(agent_trajs, verbose)
        fisher.diagonal().add_(self.fisher_reg)
        return torch.linalg.solve(fisher, g)

    def fisher_solve_cg_streaming(self, agent_trajs, g: torch.Tensor, max_iters: int, tol: float, verbose: bool = True) -> torch.Tensor:
        x = torch.zeros(self.policy_num_params, dtype=torch.float32, device=self.device)
        r = g.detach().clone()
        p = r.clone()

        with torch.no_grad():
            r_dot_r = torch.dot(r, r)
            g_norm = torch.linalg.vector_norm(g)

        if g_norm == 0:
            self.cg_iterations = 0
            self.cg_converged = True
            self.cg_final_relative_residual = 0.0
            return x

        self.cg_iterations = 0
        self.cg_converged = False

        for _ in tqdm(range(max_iters), desc="Fisher solve CG", leave=False, disable=not verbose):
            Fp = self._fisher_vector_product(agent_trajs, p, verbose=False)

            with torch.no_grad():
                p_dot_Fp = torch.dot(p, Fp)

                if not torch.isfinite(p_dot_Fp):
                    raise FloatingPointError(f"CG encountered non-finite p^T (F + lambda * I) p: {p_dot_Fp.item()}.")

                if p_dot_Fp <= 0:
                    raise FloatingPointError(f"CG expected positive p^T (F + lambda * I) p, got {p_dot_Fp.item():.3e}.")

                alpha = r_dot_r / p_dot_Fp

                x.add_(p, alpha=alpha)
                r.add_(Fp, alpha=-alpha)

                self.cg_iterations += 1

                r_new_dot_r_new = torch.dot(r, r)
                if torch.sqrt(r_new_dot_r_new) <= tol * g_norm:
                    r_dot_r = r_new_dot_r_new
                    self.cg_converged = True
                    break

                beta = r_new_dot_r_new / r_dot_r
                p.mul_(beta).add_(r)
                r_dot_r = r_new_dot_r_new

        with torch.no_grad():
            self.cg_final_relative_residual = (torch.sqrt(r_dot_r) / g_norm).item()

        return x

    def fisher_solve_sketch_streaming(self, agent_trajs, g: torch.Tensor, sketch_size: int, compute_condition_numbers: bool = False, verbose: bool = True) -> torch.Tensor:
        sketch = CBSCFD(dim=self.policy_num_params, m=sketch_size, reg=self.fisher_reg, dtype=torch.float32, decomposition=self.sketch_decomposition)

        states_buffer = []
        actions_buffer = []
        weights_buffer = []
        buffer_size = 0

        def flush():
            nonlocal buffer_size

            batch_states = torch.cat(states_buffer, dim=0)
            batch_actions = torch.cat(actions_buffer, dim=0)
            batch_weights = torch.cat(weights_buffer, dim=0)

            grad_log_pi_a_s = self._grad_log_pi_a_s(batch_states, batch_actions)  # (B, policy_dim)

            with torch.no_grad():
                row_scale = torch.sqrt(((self.alpha + self.beta) / len(agent_trajs)) * batch_weights)  # (B,)
                X_rows = row_scale.reshape(-1, 1) * grad_log_pi_a_s  # (B, policy_dim)

            sketch.extend(X_rows)

            states_buffer.clear()
            actions_buffer.clear()
            weights_buffer.clear()
            buffer_size = 0

        for traj in tqdm(agent_trajs, desc="Fisher sketch", leave=False, disable=not verbose):
            states = to_device(traj["states"], self.device)
            actions = to_device(traj["actions"], self.device)
            T = states.size(0)
            weights = discount_weights(T, self.gamma, self.device, torch.float32)

            start = 0
            while start < T:
                take = min(self.fisher_batch_size - buffer_size, T - start)

                states_buffer.append(states[start : start + take])
                actions_buffer.append(actions[start : start + take])
                weights_buffer.append(weights[start : start + take])

                buffer_size += take
                start += take

                if buffer_size == self.fisher_batch_size:
                    flush()

        if buffer_size > 0:
            flush()

        out = sketch.solve(g, compute_condition_numbers=compute_condition_numbers)
        self._update_sketch_profiling(sketch)
        return out

    # MATERIALIZED VERSIONS

    @torch.no_grad()
    def fisher_solve_explicit_fisher_materialized(self, D: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        F = D.T @ D
        F.diagonal().add_(self.fisher_reg)
        return torch.linalg.solve(F, g)

    @torch.no_grad()
    def fisher_solve_cg_materialized(self, D: torch.Tensor, g: torch.Tensor, max_iters: int, tol: float, verbose: bool = True) -> torch.Tensor:
        x = torch.zeros(self.policy_num_params, dtype=torch.float32, device=self.device)
        r = g.detach().clone()
        p = r.clone()

        r_dot_r = torch.dot(r, r)
        g_norm = torch.linalg.vector_norm(g)

        if g_norm == 0:
            self.cg_iterations = 0
            self.cg_converged = True
            self.cg_final_relative_residual = 0.0
            return x

        self.cg_iterations = 0
        self.cg_converged = False

        for _ in tqdm(range(max_iters), desc="Fisher solve CG", leave=False, disable=not verbose):
            Dp = D @ p
            Fp = D.T @ Dp + self.fisher_reg * p

            p_dot_Fp = torch.dot(p, Fp)

            if not torch.isfinite(p_dot_Fp):
                raise FloatingPointError(f"CG encountered non-finite p^T (F + lambda * I) p: {p_dot_Fp.item()}.")

            if p_dot_Fp <= 0:
                raise FloatingPointError(f"CG expected positive p^T (F + lambda * I) p, got {p_dot_Fp.item():.3e}.")

            alpha = r_dot_r / p_dot_Fp

            x.add_(p, alpha=alpha)
            r.add_(Fp, alpha=-alpha)

            self.cg_iterations += 1

            r_new_dot_r_new = torch.dot(r, r)
            if torch.sqrt(r_new_dot_r_new) <= tol * g_norm:
                r_dot_r = r_new_dot_r_new
                self.cg_converged = True
                break

            beta = r_new_dot_r_new / r_dot_r
            p.mul_(beta).add_(r)
            r_dot_r = r_new_dot_r_new

        self.cg_final_relative_residual = (torch.sqrt(r_dot_r) / g_norm).item()

        return x

    @torch.no_grad()
    def fisher_solve_sketch_materialized(self, D: torch.Tensor, g: torch.Tensor, sketch_size: int, compute_condition_numbers: bool = False) -> torch.Tensor:
        sketch = CBSCFD(dim=self.policy_num_params, m=sketch_size, reg=self.fisher_reg, dtype=D.dtype, decomposition=self.sketch_decomposition)
        sketch.extend(D)
        out = sketch.solve(g, compute_condition_numbers=compute_condition_numbers)

        self._update_sketch_profiling(sketch)
        return out

    def hypergradient(self, expert_trajs, agent_trajs, implementation: Literal["streaming", "materialized"], compute_condition_numbers: bool = False):
        self.condition_numbers = {}
        self.condition_time = 0.0

        # 1. Outer gradient
        with ResourceMonitor() as monitor:
            d_outer_d_policy = self.d_outer_d_policy(expert_trajs)

        self.outer_grad_time = monitor.elapsed
        self.outer_grad_start_rss_mb = monitor.metrics["start_rss_mb"]
        self.outer_grad_peak_rss_mb = monitor.metrics["peak_rss_mb"]
        self.outer_grad_end_rss_mb = monitor.metrics["end_rss_mb"]
        self.outer_grad_peak_rss_increase_mb = monitor.metrics["peak_rss_increase_mb"]
        self.outer_grad_retained_rss_mb = monitor.metrics["retained_rss_mb"]
        self.outer_grad_released_from_peak_mb = monitor.metrics["released_from_peak_mb"]

        # 2. Inverse-Fisher-vector product
        fisher_condition_time = 0.0

        if self.mode == "identity":
            with ResourceMonitor() as monitor:
                fisher_inv_d_outer_d_policy = d_outer_d_policy

        elif implementation == "materialized":
            D = self._weighted_score_matrix(agent_trajs)

            # # HARDCODE
            # d_path = os.getenv("D_PATH")
            # g_path = os.getenv("G_PATH")

            # if d_path is not None:
            #     path = Path(d_path)
            #     path.parent.mkdir(parents=True, exist_ok=True)
            #     torch.save(D.detach().cpu(), path)
            #     print(f"Saved D matrix to {path}")

            # if g_path is not None:
            #     path = Path(g_path)
            #     path.parent.mkdir(parents=True, exist_ok=True)
            #     torch.save(d_outer_d_policy.detach().cpu(), path)
            #     print(f"Saved g vector to {path}")

            # if d_path is not None or g_path is not None:
            #     raise SystemExit(0)

            try:
                if compute_condition_numbers:
                    start = time.perf_counter()
                    self.condition_numbers = self.fisher_condition_numbers_materialized(D)
                    fisher_condition_time = time.perf_counter() - start
                with ResourceMonitor() as monitor:
                    if self.mode == "explicit":
                        fisher_inv_d_outer_d_policy = self.fisher_solve_explicit_fisher_materialized(D, d_outer_d_policy)
                    elif self.mode == "cg":
                        fisher_inv_d_outer_d_policy = self.fisher_solve_cg_materialized(D, d_outer_d_policy, self.cg_max_iters, self.cg_tol)
                    elif self.mode == "sketch":
                        fisher_inv_d_outer_d_policy = self.fisher_solve_sketch_materialized(D, d_outer_d_policy, self.sketch_size, compute_condition_numbers)
                    else:
                        raise ValueError(f"Unknown Fisher solve mode: {self.mode}. Expected one of {'explicit', 'cg', 'sketch'}.")
            finally:
                del D

        elif implementation == "streaming":
            if compute_condition_numbers:
                start = time.perf_counter()
                self.condition_numbers = self.fisher_condition_numbers_streaming(agent_trajs)
                fisher_condition_time = time.perf_counter() - start

            with ResourceMonitor() as monitor:
                if self.mode == "explicit":
                    fisher_inv_d_outer_d_policy = self.fisher_solve_explicit_fisher_streaming(agent_trajs, d_outer_d_policy)
                elif self.mode == "cg":
                    fisher_inv_d_outer_d_policy = self.fisher_solve_cg_streaming(agent_trajs, d_outer_d_policy, self.cg_max_iters, self.cg_tol)
                elif self.mode == "sketch":
                    fisher_inv_d_outer_d_policy = self.fisher_solve_sketch_streaming(agent_trajs, d_outer_d_policy, self.sketch_size, compute_condition_numbers)
                else:
                    raise ValueError(f"Unknown Fisher solve mode: {self.mode}. Expected one of {'explicit', 'cg', 'sketch'}.")

        else:
            raise ValueError(f"Unknown Fisher implementation: {implementation}. Expected one of {'streaming', 'materialized'}.")

        # Only the sketch diagnostic runs inside the solve monitor.
        self.fisher_solve_time = monitor.elapsed - self.condition_time
        self.condition_time += fisher_condition_time
        self.fisher_solve_start_rss_mb = monitor.metrics["start_rss_mb"]
        self.fisher_solve_peak_rss_mb = monitor.metrics["peak_rss_mb"]
        self.fisher_solve_end_rss_mb = monitor.metrics["end_rss_mb"]
        self.fisher_solve_peak_rss_increase_mb = monitor.metrics["peak_rss_increase_mb"]
        self.fisher_solve_retained_rss_mb = monitor.metrics["retained_rss_mb"]
        self.fisher_solve_released_from_peak_mb = monitor.metrics["released_from_peak_mb"]
        
        # 3. Cross product
        with ResourceMonitor() as monitor:
            hypergradient = -self.d_inner_d_cross_vec_product(agent_trajs, fisher_inv_d_outer_d_policy, self.use_baseline)

        self.cross_product_time = monitor.elapsed
        self.cross_product_start_rss_mb = monitor.metrics["start_rss_mb"]
        self.cross_product_peak_rss_mb = monitor.metrics["peak_rss_mb"]
        self.cross_product_end_rss_mb = monitor.metrics["end_rss_mb"]
        self.cross_product_peak_rss_increase_mb = monitor.metrics["peak_rss_increase_mb"]
        self.cross_product_retained_rss_mb = monitor.metrics["retained_rss_mb"]
        self.cross_product_released_from_peak_mb = monitor.metrics["released_from_peak_mb"]

        return hypergradient

    def step(self, expert_trajs, agent_trajs, compute_condition_numbers: bool = False) -> torch.Tensor:
        with ResourceMonitor() as monitor:
            hypergradient = self.hypergradient(expert_trajs, agent_trajs, self.implementation, compute_condition_numbers)

        self.hypergradient_time = monitor.elapsed - self.condition_time
        self.hypergradient_start_rss_mb = monitor.metrics["start_rss_mb"]
        self.hypergradient_peak_rss_mb = monitor.metrics["peak_rss_mb"]
        self.hypergradient_end_rss_mb = monitor.metrics["end_rss_mb"]
        self.hypergradient_peak_rss_increase_mb = monitor.metrics["peak_rss_increase_mb"]
        self.hypergradient_retained_rss_mb = monitor.metrics["retained_rss_mb"]
        self.hypergradient_released_from_peak_mb = monitor.metrics["released_from_peak_mb"]

        if not torch.isfinite(hypergradient).all():
            raise FloatingPointError("FisherNHD gradient contains NaN or Inf.")

        self.raw_grad_norm = hypergradient.norm().item()
        if self.max_grad_norm is not None and self.raw_grad_norm > self.max_grad_norm:
            hypergradient = hypergradient * (self.max_grad_norm / self.raw_grad_norm)
        self.clipped_grad_norm = hypergradient.norm().item()

        self.optimizer.zero_grad()
        assign_flat_gradients(self.reward, hypergradient)
        self.optimizer.step()

        if self.scheduler:
            self.scheduler.step()

        return hypergradient

    def d_inner_d_policy(self, trajs, policy_old: Policy = None, verbose: bool = True) -> torch.Tensor:
        """
        Compute d_L_inner / d_theta.
        DIAGNOSTICS ONLY.
        """
        if self.beta > 0 and policy_old is None:
            raise ValueError("policy_old is required when beta > 0.")

        out = torch.zeros(self.policy_num_params, dtype=torch.float32, device=self.device)

        policy_params = list(self.policy.parameters())

        for traj in tqdm(trajs, desc="Inner gradient", leave=False, disable=not verbose):
            states = to_device(traj["states"], self.device)
            actions = to_device(traj["actions"], self.device)

            log_probs = self.policy.log_prob(states, actions)
            rewards = self.reward(states, actions).detach()

            T = log_probs.numel()
            weights = discount_weights(T, self.gamma, self.device, log_probs.dtype)

            if self.beta > 0:
                with torch.no_grad():
                    old_log_probs = policy_old.log_prob(states, actions)
                per_step_loss = weights * ((self.alpha + self.beta) * log_probs.detach() - self.beta * old_log_probs - rewards)
            else:
                per_step_loss = weights * (self.alpha * log_probs.detach() - rewards)

            tail_losses = torch.flip(torch.cumsum(torch.flip(per_step_loss, dims=[0]), dim=0), dims=[0]).detach()

            score_term = torch.autograd.grad(
                outputs=(tail_losses * log_probs).sum(),
                inputs=policy_params,
                retain_graph=True,
                create_graph=False,
            )
            score_term = flat_grad(score_term).detach()

            direct_term = torch.autograd.grad(
                outputs=(self.alpha + self.beta) * (weights * log_probs).sum(),
                inputs=policy_params,
                retain_graph=False,
                create_graph=False,
            )
            direct_term = flat_grad(direct_term).detach()

            out.add_(score_term)
            out.add_(direct_term)

        out.div_(len(trajs))
        return out
