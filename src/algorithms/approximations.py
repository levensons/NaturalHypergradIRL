import time
from typing import Literal

import torch

from src.utils.resources import ResourceMonitor


class CBSCFD:
    def __init__(
        self,
        dim: int,
        m: int,
        reg: float,
        dtype: torch.dtype = torch.float32,
        decomposition: Literal["svd", "qr_svd"] = "svd",
    ):
        if decomposition not in {"svd", "qr_svd"}:
            raise ValueError(f"Unknown CBSCFD decomposition: {decomposition}.")

        if m <= 0:
            raise ValueError(f"`m` must be positive, got m={m}.")

        if 2 * m > dim:
            raise ValueError(f"`m` must satisfy 2 * m <= dim, got m={m}, dim={dim}.")

        if reg <= 0:
            raise ValueError(f"`reg` must be positive, got reg={reg}.")

        self.dim = dim
        self.m = m
        self.dtype = dtype
        self.decomposition = decomposition

        self.alpha = torch.tensor(reg, dtype=self.dtype)
        self.Z = torch.zeros(2 * m, dim, dtype=self.dtype)
        self.H = torch.full(size=(m,), fill_value=1 / reg, dtype=self.dtype)

        self.ptr = m

        # Metrics
        self.iteration_count = 0
        self.extend_time = 0.0
        self.extend_count = 0
        self.svd_time = 0.0
        self.svd_count = 0
        self.solve_time = 0.0
        self.condition_time = 0.0
        self.condition_numbers: dict[str, float] | None = None
        self.rows_processed = 0
        self.svd_peak_rss_increase_mb = 0.0
        self.qr_peak_rss_increase_mb = 0.0
        self.matmul_peak_rss_increase_mb = 0.0
        self.sketch_update_peak_rss_increase_mb = 0.0

    @torch.no_grad()
    def extend(self, rows: torch.Tensor):
        start_extend = time.perf_counter()

        if rows.ndim == 1:
            rows = rows.unsqueeze(0)
        if rows.ndim != 2:
            raise ValueError(f"`rows` must have shape ({self.dim},) or (n, {self.dim}), got {tuple(rows.shape)}.")
        if rows.shape[1] != self.dim:
            raise ValueError(f"`rows` must have last dimension {self.dim}, got {tuple(rows.shape)}.")
        
        # rows: (batch_size, dim)
        rows = rows.to(device=self.Z.device, dtype=self.Z.dtype)
        self.condition_numbers = None

        self.rows_processed += rows.shape[0]

        start = 0
        while start < rows.shape[0]:
            self.iteration_count += 1

            take = min(2 * self.m - self.ptr, rows.shape[0] - start)

            self.Z[self.ptr : self.ptr + take].copy_(rows[start : start + take])
            self.ptr += take

            if self.ptr == 2 * self.m:
                if self.decomposition == "qr_svd":
                    # A must remain unchanged until U.T @ A is fully computed.
                    # mode="r" returns an empty Q and R; no Q is materialized.
                    # Compare the entire QR + small-SVD path with full SVD.
                    start_svd = time.perf_counter()

                    with ResourceMonitor() as monitor:
                        _, R = torch.linalg.qr(self.Z.T, mode="r")
                    self.qr_peak_rss_increase_mb = max(self.qr_peak_rss_increase_mb, monitor.metrics["peak_rss_increase_mb"])

                    with ResourceMonitor() as monitor:
                        U, S, _ = torch.linalg.svd(R.T, full_matrices=False)
                    self.svd_peak_rss_increase_mb = max(self.svd_peak_rss_increase_mb, monitor.metrics["peak_rss_increase_mb"])

                    self.svd_time += time.perf_counter() - start_svd
                    self.svd_count += 1

                    delta = S[self.m - 1].square()
                    q = (S[:self.m].square() - delta).clamp(min=0.0)
                    ratio = torch.zeros_like(q)
                    positive = S[:self.m] > 0
                    ratio[positive] = q[positive].sqrt() / S[:self.m][positive]

                    with ResourceMonitor() as monitor:
                        top = (U[:, :self.m].T @ self.Z) * ratio[:, None]
                    self.matmul_peak_rss_increase_mb = max(self.matmul_peak_rss_increase_mb, monitor.metrics["peak_rss_increase_mb"])

                    self.alpha.add_(delta)

                    with ResourceMonitor() as monitor:
                        self.Z[:self.m].copy_(top)
                        self.Z[self.m:].zero_()
                        self.H.copy_(1 / (q + self.alpha))
                    self.sketch_update_peak_rss_increase_mb = max(self.sketch_update_peak_rss_increase_mb, monitor.metrics["peak_rss_increase_mb"])

                    del R, U, S, q, ratio, positive, top

                elif self.decomposition == "svd":
                    start_svd = time.perf_counter()
                    with ResourceMonitor() as monitor:
                        _, S, Vh = torch.linalg.svd(self.Z, full_matrices=False)
                    self.svd_peak_rss_increase_mb = max(self.svd_peak_rss_increase_mb, monitor.metrics["peak_rss_increase_mb"])
                    self.svd_time += time.perf_counter() - start_svd
                    self.svd_count += 1

                    delta = S[self.m - 1].square()
                    self.alpha.add_(delta)
                    S.square_().sub_(delta).clamp_(min=0.0).sqrt_()

                    with ResourceMonitor() as monitor:
                        Vh.mul_(S.unsqueeze(1))
                        self.Z.copy_(Vh)
                        self.Z[self.m:].zero_()
                        self.H.copy_(1 / (S[:self.m].square() + self.alpha))
                    self.sketch_update_peak_rss_increase_mb = max(self.sketch_update_peak_rss_increase_mb, monitor.metrics["peak_rss_increase_mb"])

                    del Vh, S

                else:
                    raise ValueError(f"Unknown CBSCFD decomposition: {self.decomposition}.")

                self.ptr = self.m

            start += take

        self.extend_time += time.perf_counter() - start_extend
        self.extend_count += 1

    @torch.no_grad()
    def get_Z(self):
        return self.Z[:self.ptr]

    @torch.no_grad()
    def get_H(self, cholesky: bool = True):
        if self.ptr == self.m:
            return torch.diag(self.H)
        
        Z = self.Z[:self.m]
        B = self.Z[self.m : self.ptr]

        I_b = torch.eye(B.shape[0], device=B.device, dtype=B.dtype)
        
        C = Z @ B.T
        P = self.H.reshape(-1, 1) * C

        K = B @ B.T - C.T @ P + self.alpha * I_b
        K = 0.5 * (K + K.T)

        del C

        if cholesky:
            L = torch.linalg.cholesky(K)
            K_inv = torch.cholesky_solve(I_b, L)
            del L
        else:
            K_inv = torch.linalg.inv(K)

        del K, I_b

        P_K_inv = P @ K_inv

        H_new = torch.empty(size=(self.ptr, self.ptr), device=Z.device, dtype=Z.dtype)

        H_new[:self.m, :self.m] = torch.diag(self.H) + P_K_inv @ P.T
        H_new[:self.m, self.m:] = -P_K_inv
        H_new[self.m:, :self.m] = -P_K_inv.T
        H_new[self.m:, self.m:] = K_inv

        H_new = 0.5 * (H_new + H_new.T)

        return H_new

    @torch.no_grad()
    def _condition_numbers(self, Z: torch.Tensor) -> dict[str, float]:
        rows = Z.double()
        largest = torch.linalg.eigvalsh(rows @ rows.T)[-1]

        # ptr < 2*m <= dim, so Z.T @ Z always has a null space.
        return {
            "ztz_condition_number": float("inf"),
            "regularized_ztz_condition_number": 1.0 + largest.item() / self.alpha.item(),
        }

    @torch.no_grad()
    def solve(self, g: torch.Tensor, cholesky: bool = True, compute_condition_numbers: bool = False):
        start_solve = time.perf_counter()

        if g.ndim != 1 or g.shape[0] != self.dim:
            raise ValueError(f"g must have shape [{self.dim}], got {g.shape}.")

        H = self.get_H(cholesky=cholesky)
        Z = self.get_Z()

        v = Z @ g
        v = H @ v
        v = Z.T @ v
        out = (g - v) / self.alpha

        self.solve_time += time.perf_counter() - start_solve

        if compute_condition_numbers:
            start = time.perf_counter()
            self.condition_numbers = self._condition_numbers(Z)
            self.condition_time += time.perf_counter() - start
        else:
            self.condition_numbers = None

        return out

    @property
    def profiling(self) -> dict:
        other_time = self.extend_time - self.svd_time
        mean_extend_time = self.extend_time / self.extend_count if self.extend_count > 0 else 0.0
        mean_svd_time = self.svd_time / self.svd_count if self.svd_count > 0 else 0.0
        mean_other_time = other_time / self.extend_count if self.extend_count > 0 else 0.0
        mean_other_per_iteration = other_time / self.iteration_count if self.iteration_count > 0 else 0.0
        svd_fraction = self.svd_time / self.extend_time if self.extend_time > 0 else 0.0

        return {
            **(self.condition_numbers or {}),
            "rows_processed": self.rows_processed,
            "iteration_count": self.iteration_count,
            "extend_count": self.extend_count,
            "svd_count": self.svd_count,

            "extend_time": self.extend_time,
            "svd_time": self.svd_time,
            "timing_schema_version": 2,
            "other_time": other_time,

            "mean_extend_time": mean_extend_time,
            "mean_svd_time": mean_svd_time,
            "mean_other_time": mean_other_time,
            "mean_other_per_iteration": mean_other_per_iteration,

            "svd_fraction": svd_fraction,
            "solve_time": self.solve_time,
            "total_time": self.extend_time + self.solve_time,

            "svd_peak_rss_increase_mb": self.svd_peak_rss_increase_mb,
            "qr_peak_rss_increase_mb": self.qr_peak_rss_increase_mb,
            "matmul_peak_rss_increase_mb": self.matmul_peak_rss_increase_mb,
            "sketch_update_peak_rss_increase_mb": self.sketch_update_peak_rss_increase_mb,
        }
