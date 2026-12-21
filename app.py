from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import sympy as sp
from plotly.subplots import make_subplots
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from scipy.signal import lombscargle
from scipy.special import gammaln
from scipy.stats import f as f_dist, qmc, spearmanr


# ======================================================================
# Core Engine: SymbolicPhysicsDiscoverer
# ======================================================================
@dataclass
class ParamSpec:
    name: str
    bounds: tuple[float, float]
    init: float | None = None
    origin: str = "base"


@dataclass
class DiscoveryEvent:
    """수식 AST에 적용되는 단일 구조 변환 이벤트"""
    tag: str
    kind: str
    params: list[ParamSpec]
    meta: dict = field(default_factory=dict)


@dataclass
class ResidualDiagnostics:
    n_inliers: int
    outlier_idx: np.ndarray
    mad_sigma: float
    durbin_watson: float
    lag1_autocorr: float
    lomb_omega: float
    lomb_f_pvalue: float
    lomb_amp: float
    deriv_corr: float
    gain_corr: float
    peak_x: float
    peak_amp: float
    peak_snr: float
    het_x_rho: float
    het_x_p: float
    het_y_rho: float
    het_y_p: float


@dataclass
class FittedState:
    expr: sp.Expr
    events: list[DiscoveryEvent]
    param_specs: list[ParamSpec]
    theta: np.ndarray
    theta_std: np.ndarray
    noise_params: np.ndarray
    heteroscedastic: bool
    best_lambda: float
    log_evidence: float
    cv_elpd: float
    d_eff: float
    corr_matrix: np.ndarray
    vif: np.ndarray
    y_pred: np.ndarray
    sigma_vec: np.ndarray
    weights: np.ndarray
    diag: ResidualDiagnostics


class SymbolicPhysicsDiscoverer:
    """
    피팅 후 숨겨진 물리 파라미터 분리 + 완전 수식 역추적 + 계통오차 분석 엔진
    - SymPy 기반 해석적 그래디언트 & AST 변환
    - Student-t 로버스트 우도 + Empirical Bayes(Laplace Evidence) + K-Fold CV ELPD
    - Fisher 정보행렬 기반 식별성·공선성(VIF, 상관, d_eff) 차단막
    - 전방 수식 발굴 + 후방 가지치기 + 이분산 계통오차 분리
    """

    def __init__(
        self,
        nu: float = 4.0,
        sobol_pow: int = 7,
        top_k: int = 6,
        lambda_grid: Sequence[float] = (0.05, 0.25, 1.0, 4.0),
        n_folds: int = 5,
        min_delta_evidence: float = 4.0,
        min_delta_elpd: float = 1.5,
        max_param_corr: float = 0.96,
        min_deff_ratio: float = 0.55,
        max_rounds: int = 6,
        seed: int = 42,
    ):
        self.nu = float(nu)
        self.sobol_pow = int(sobol_pow)
        self.top_k = int(top_k)
        self.lambda_grid = tuple(float(v) for v in lambda_grid)
        self.n_folds = int(n_folds)
        self.min_delta_evidence = float(min_delta_evidence)
        self.min_delta_elpd = float(min_delta_elpd)
        self.max_param_corr = float(max_param_corr)
        self.min_deff_ratio = float(min_deff_ratio)
        self.max_rounds = int(max_rounds)
        self.seed = int(seed)

        self.x_sym = sp.Symbol("x", real=True)
        self.history: list[str] = []

    # ------------------------------------------------------------------
    # 1. SymPy AST 조립 및 해석적 모델/야코비안 컴파일
    # ------------------------------------------------------------------
    def _build_ast(
        self,
        base_expr: sp.Expr,
        base_params: list[ParamSpec],
        events: list[DiscoveryEvent],
        x_mid: float,
        x_half: float,
        x_min: float,
    ) -> tuple[sp.Expr, list[ParamSpec]]:
        x = self.x_sym
        cur_base = base_expr
        mult_expr = sp.Integer(1)
        add_terms: list[sp.Expr] = []
        all_params = list(base_params)

        xm = sp.Float(x_mid)
        xh = sp.Float(x_half)
        x0 = sp.Float(x_min)

        for ev in events:
            all_params.extend(ev.params)
            syms = [sp.Symbol(p.name, real=True) for p in ev.params]

            if ev.kind == "x_offset":
                cur_base = cur_base.subs(x, x + syms[0])
            elif ev.kind == "gain_drift":
                mult_expr = mult_expr * (1 + syms[0] * (x - xm) / xh)
            elif ev.kind == "const_offset":
                add_terms.append(syms[0])
            elif ev.kind == "linear_drift":
                add_terms.append(syms[0] * (x - xm))
            elif ev.kind == "quad_drift":
                add_terms.append(syms[0] * (x - xm) ** 2)
            elif ev.kind == "periodic":
                a_s, b_s, w_s = syms
                add_terms.append(a_s * sp.cos(w_s * (x - xm)) + b_s * sp.sin(w_s * (x - xm)))
            elif ev.kind == "gaussian_peak":
                A_s, mu_s, sig_s = syms
                add_terms.append(A_s * sp.exp(-((x - mu_s) / sig_s) ** 2 / 2))
            elif ev.kind == "exp_background":
                A_s, k_s = syms
                add_terms.append(A_s * sp.exp(-k_s * (x - x0)))

        full_expr = mult_expr * cur_base
        for term in add_terms:
            full_expr = full_expr + term
        return full_expr, all_params

    def _compile_model(self, expr: sp.Expr, param_specs: list[ParamSpec]):
        x = self.x_sym
        p_syms = [sp.Symbol(p.name, real=True) for p in param_specs]
        f_raw = sp.lambdify((x, *p_syms), expr, modules="numpy")
        df_raw = [sp.lambdify((x, *p_syms), sp.diff(expr, ps), modules="numpy") for ps in p_syms]
        dfdx_raw = sp.lambdify((x, *p_syms), sp.diff(expr, x), modules="numpy")

        def eval_f_and_jac(x_arr: np.ndarray, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                y_val = np.broadcast_to(np.asarray(f_raw(x_arr, *theta), dtype=float), x_arr.shape).copy()
                J = np.empty((x_arr.size, len(theta)), dtype=float)
                for j, fn in enumerate(df_raw):
                    J[:, j] = np.broadcast_to(np.asarray(fn(x_arr, *theta), dtype=float), x_arr.shape)
            return y_val, J

        def eval_dfdx(x_arr: np.ndarray, theta: np.ndarray) -> np.ndarray:
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                return np.broadcast_to(np.asarray(dfdx_raw(x_arr, *theta), dtype=float), x_arr.shape).copy()

        return eval_f_and_jac, eval_dfdx

    # ------------------------------------------------------------------
    # 2. 로버스트(동분산/이분산) Student-t MAP + Laplace Evidence + CV
    # ------------------------------------------------------------------
    @staticmethod
    def _estimate_noise_scale(x: np.ndarray, y: np.ndarray) -> float:
        order = np.argsort(x)
        dy = np.diff(y[order])
        mad_dy = np.median(np.abs(dy - np.median(dy)))
        sigma_est = mad_dy / (0.67448975 * np.sqrt(2.0))
        return float(max(sigma_est, 1e-4 * (np.std(y) + 1e-8), 1e-8))

    def _student_t_loglik(self, r: np.ndarray, sigma_vec: np.ndarray) -> float:
        nu = self.nu
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            c0 = gammaln(0.5 * (nu + 1.0)) - gammaln(0.5 * nu) - 0.5 * np.log(np.pi * nu)
            ll = np.sum(c0 - np.log(sigma_vec) - 0.5 * (nu + 1.0) * np.log1p((r / sigma_vec) ** 2 / nu))
        return float(ll) if np.isfinite(ll) else -1e12

    def _make_obj_and_grad(
        self,
        eval_f_and_jac,
        x: np.ndarray,
        y: np.ndarray,
        center: np.ndarray,
        half: np.ndarray,
        log_sigma0: float,
        lam: float,
        heteroscedastic: bool = False,
        x_tilde: np.ndarray | None = None,
        y_tilde: np.ndarray | None = None,
    ):
        d = center.size
        nu = self.nu
        tau_s = 2.0
        tau_eta = 1.5
        c0 = gammaln(0.5 * (nu + 1.0)) - gammaln(0.5 * nu) - 0.5 * np.log(np.pi * nu)

        def fun_and_grad(z: np.ndarray) -> tuple[float, np.ndarray]:
            u = z[:d]
            theta = center + half * u
            y_pred, J_theta = eval_f_and_jac(x, theta)
            if not (np.all(np.isfinite(y_pred)) and np.all(np.isfinite(J_theta))):
                return 1e12, np.zeros_like(z)

            r = y - y_pred
            if heteroscedastic:
                l0, ex, ey = z[d], z[d + 1], z[d + 2]
                log_s = np.clip(l0 + ex * x_tilde + ey * y_tilde, -15.0, 15.0)
            else:
                l0 = z[d]
                log_s = np.full(x.size, np.clip(l0, -15.0, 15.0))

            s2 = np.exp(2.0 * log_s)
            denom = nu * s2 + r * r
            w = (nu + 1.0) / denom

            ll = np.sum(c0 - log_s - 0.5 * (nu + 1.0) * np.log1p((r * r) / (nu * s2)))
            lp_u = -0.5 * d * np.log(2.0 * np.pi) + 0.5 * d * np.log(lam) - 0.5 * lam * float(np.dot(u, u))
            lp_s = -0.5 * np.log(2.0 * np.pi) - np.log(tau_s) - 0.5 * ((l0 - log_sigma0) / tau_s) ** 2

            if heteroscedastic:
                lp_eta = (
                    -np.log(2.0 * np.pi)
                    - 2.0 * np.log(tau_eta)
                    - 0.5 * (ex * ex + ey * ey) / (tau_eta * tau_eta)
                )
            else:
                lp_eta = 0.0

            neg_lp = -(ll + lp_u + lp_s + lp_eta)
            if not np.isfinite(neg_lp):
                return 1e12, np.zeros_like(z)

            grad = np.empty_like(z)
            grad[:d] = -half * (J_theta.T @ (w * r)) + lam * u
            d_nll_dlog_s = 1.0 - w * r * r
            grad[d] = np.sum(d_nll_dlog_s) + (l0 - log_sigma0) / (tau_s * tau_s)
            if heteroscedastic:
                grad[d + 1] = np.dot(d_nll_dlog_s, x_tilde) + ex / (tau_eta * tau_eta)
                grad[d + 2] = np.dot(d_nll_dlog_s, y_tilde) + ey / (tau_eta * tau_eta)

            if not np.all(np.isfinite(grad)):
                return 1e12, np.zeros_like(z)
            return float(neg_lp), grad

        return fun_and_grad

    @staticmethod
    def _hessian_from_grad(fun_and_grad, z: np.ndarray, z_bounds: list[tuple[float, float]]) -> np.ndarray:
        D = z.size
        z_c = z.copy()
        h = np.empty(D)
        for i, (lo, hi) in enumerate(z_bounds):
            h[i] = min(1e-4, 0.15 * (hi - lo))
            z_c[i] = np.clip(z_c[i], lo + h[i], hi - h[i])

        H = np.zeros((D, D), dtype=float)
        for i in range(D):
            ei = np.zeros(D)
            ei[i] = h[i]
            _, gp = fun_and_grad(z_c + ei)
            _, gm = fun_and_grad(z_c - ei)
            H[:, i] = (gp - gm) / (2.0 * h[i])
        return 0.5 * (H + H.T)

    def _fit_state(
        self,
        expr: sp.Expr,
        events: list[DiscoveryEvent],
        param_specs: list[ParamSpec],
        x: np.ndarray,
        y: np.ndarray,
        log_sigma0: float,
        warm_theta: np.ndarray | None = None,
        heteroscedastic: bool = False,
        x_tilde: np.ndarray | None = None,
        y_tilde: np.ndarray | None = None,
        run_cv: bool = True,
    ) -> FittedState:
        d = len(param_specs)
        lo = np.array([p.bounds[0] for p in param_specs], dtype=float)
        hi = np.array([p.bounds[1] for p in param_specs], dtype=float)
        center = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo)

        eval_f_and_jac, eval_dfdx = self._compile_model(expr, param_specs)

        noise_bounds = [(log_sigma0 - 5.0, log_sigma0 + 5.0)]
        noise_init = [log_sigma0]
        if heteroscedastic:
            noise_bounds += [(-3.0, 3.0), (-3.0, 3.0)]
            noise_init += [0.0, 0.0]
        z_bounds = [(-1.0, 1.0)] * d + noise_bounds

        init_u_list: list[np.ndarray] = []
        if warm_theta is not None:
            u_warm = np.clip((warm_theta - center) / half, -0.95, 0.95)
            init_u_list.append(u_warm)

        spec_init = np.array(
            [p.init if p.init is not None else c for p, c in zip(param_specs, center)], dtype=float
        )
        u_spec = np.clip((spec_init - center) / half, -0.95, 0.95)
        init_u_list.append(u_spec)

        sampler = qmc.Sobol(d=d, scramble=True, seed=self.seed)
        U_sobol = 2.0 * sampler.random_base2(m=self.sobol_pow) - 1.0

        if warm_theta is not None:
            rng_loc = np.random.default_rng(self.seed + d)
            n_prev = min(d, warm_theta.size)
            n_hyb = min(32, U_sobol.shape[0])
            U_hybrid = U_sobol[:n_hyb].copy()
            U_hybrid[:, :n_prev] = np.clip(
                u_warm[:n_prev] + rng_loc.normal(0.0, 0.15, size=(n_hyb, n_prev)), -0.95, 0.95
            )
            U_pool = np.vstack([np.asarray(init_u_list), U_hybrid, U_sobol])
        else:
            U_pool = np.vstack([np.asarray(init_u_list), U_sobol])

        base_lam = self.lambda_grid[min(1, len(self.lambda_grid) - 1)]
        base_fg = self._make_obj_and_grad(
            eval_f_and_jac, x, y, center, half, log_sigma0, base_lam, heteroscedastic, x_tilde, y_tilde
        )
        scores = np.array([base_fg(np.concatenate([u, noise_init]))[0] for u in U_pool])
        top_idx = np.argsort(scores)[: min(self.top_k, U_pool.shape[0])]
        starts = [np.concatenate([U_pool[i], noise_init]) for i in top_idx]
        if warm_theta is not None:
            starts.insert(0, np.concatenate([u_warm, noise_init]))

        best_pack = None
        D_total = d + len(noise_init)
        for lam in self.lambda_grid:
            fg = self._make_obj_and_grad(
                eval_f_and_jac, x, y, center, half, log_sigma0, lam, heteroscedastic, x_tilde, y_tilde
            )
            best_res = None
            for z0 in starts:
                res = minimize(fg, z0, method="L-BFGS-B", jac=True, bounds=z_bounds)
                if best_res is None or res.fun < best_res.fun:
                    best_res = res

            z_map = best_res.x
            starts.append(z_map)

            H = self._hessian_from_grad(fg, z_map, z_bounds)
            eigvals, eigvecs = np.linalg.eigh(H)
            eigvals_safe = np.maximum(eigvals, 1e-5)

            log_det_H = float(np.sum(np.log(eigvals_safe)))
            log_evid = float(-best_res.fun + 0.5 * D_total * np.log(2.0 * np.pi) - 0.5 * log_det_H)

            H_data_u = H[:d, :d] - lam * np.eye(d)
            alpha = np.maximum(np.linalg.eigvalsh(H_data_u), 0.0)
            d_eff = float(np.sum(alpha / (alpha + lam)))
            cov_z = (eigvecs / eigvals_safe) @ eigvecs.T

            if best_pack is None or log_evid > best_pack["log_evid"]:
                best_pack = {
                    "lam": lam,
                    "z_map": z_map,
                    "cov_u": cov_z[:d, :d],
                    "log_evid": log_evid,
                    "d_eff": d_eff,
                }

        z_map = best_pack["z_map"]
        u_map = z_map[:d]
        noise_params = z_map[d:]
        lam_best = best_pack["lam"]
        cov_u = best_pack["cov_u"]

        theta_map = center + half * u_map
        theta_std = half * np.sqrt(np.maximum(np.diag(cov_u), 0.0))

        std_u = np.sqrt(np.maximum(np.diag(cov_u), 1e-12))
        corr_mat = np.clip(cov_u / np.outer(std_u, std_u), -1.0, 1.0)
        np.fill_diagonal(corr_mat, 1.0)
        vif = np.maximum(np.diag(np.linalg.pinv(corr_mat)), 1.0)

        cv_elpd = 0.0
        if run_cv:
            rng = np.random.default_rng(self.seed)
            folds = np.array_split(rng.permutation(x.size), self.n_folds)
            lo_z = np.array([b[0] for b in z_bounds])
            hi_z = np.array([b[1] for b in z_bounds])
            for k in range(self.n_folds):
                va = folds[k]
                tr = np.concatenate([folds[j] for j in range(self.n_folds) if j != k])
                fg_tr = self._make_obj_and_grad(
                    eval_f_and_jac,
                    x[tr],
                    y[tr],
                    center,
                    half,
                    log_sigma0,
                    lam_best,
                    heteroscedastic,
                    None if x_tilde is None else x_tilde[tr],
                    None if y_tilde is None else y_tilde[tr],
                )
                inits_f = [z_map, np.clip(z_map + rng.normal(0.0, 0.08, size=D_total), lo_z, hi_z)]
                res_f = min(
                    (minimize(fg_tr, z0, method="L-BFGS-B", jac=True, bounds=z_bounds) for z0 in inits_f),
                    key=lambda r: r.fun,
                )
                th_f = center + half * res_f.x[:d]
                y_va, _ = eval_f_and_jac(x[va], th_f)
                if heteroscedastic:
                    s_va = np.exp(
                        res_f.x[d] + res_f.x[d + 1] * x_tilde[va] + res_f.x[d + 2] * y_tilde[va]
                    )
                else:
                    s_va = np.full(va.size, np.exp(res_f.x[d]))
                cv_elpd += self._student_t_loglik(y[va] - y_va, s_va)

        y_pred, _ = eval_f_and_jac(x, theta_map)
        dfdx = eval_dfdx(x, theta_map)
        if heteroscedastic:
            sigma_vec = np.exp(noise_params[0] + noise_params[1] * x_tilde + noise_params[2] * y_tilde)
        else:
            sigma_vec = np.full(x.size, np.exp(noise_params[0]))

        r = y - y_pred
        irls_w = (self.nu + 1.0) / (self.nu * sigma_vec**2 + r**2)
        irls_w_rel = irls_w / (np.max(irls_w) + 1e-12)

        diag = self._diagnose_residuals(x, y_pred, r, dfdx)

        return FittedState(
            expr=expr,
            events=list(events),
            param_specs=list(param_specs),
            theta=theta_map,
            theta_std=theta_std,
            noise_params=noise_params,
            heteroscedastic=heteroscedastic,
            best_lambda=lam_best,
            log_evidence=best_pack["log_evid"],
            cv_elpd=float(cv_elpd),
            d_eff=best_pack["d_eff"],
            corr_matrix=corr_mat,
            vif=vif,
            y_pred=y_pred,
            sigma_vec=sigma_vec,
            weights=irls_w_rel,
            diag=diag,
        )

    # ------------------------------------------------------------------
    # 3. 잔차 구조 정밀 진단
    # ------------------------------------------------------------------
    @staticmethod
    def _diagnose_residuals(
        x: np.ndarray, y_pred: np.ndarray, r: np.ndarray, dfdx: np.ndarray
    ) -> ResidualDiagnostics:
        order = np.argsort(x)
        xs, ys, rs, dfs = x[order], y_pred[order], r[order], dfdx[order]

        med_r = np.median(rs)
        mad_sigma = float(max(1.4826 * np.median(np.abs(rs - med_r)), 1e-8))
        inlier_mask_sorted = np.abs(rs - med_r) <= 4.0 * mad_sigma
        if np.sum(inlier_mask_sorted) < 5:
            inlier_mask_sorted = np.ones_like(rs, dtype=bool)
        outlier_idx = order[~inlier_mask_sorted]

        xi, yi, ri, dfi = (
            xs[inlier_mask_sorted],
            ys[inlier_mask_sorted],
            rs[inlier_mask_sorted],
            dfs[inlier_mask_sorted],
        )
        n_in = xi.size

        dw = float(np.sum(np.diff(ri) ** 2) / (np.sum(ri**2) + 1e-12))
        rc = ri - np.mean(ri)
        lag1 = float(np.dot(rc[:-1], rc[1:]) / (np.dot(rc, rc) + 1e-12)) if n_in > 3 else 0.0

        x_span = float(xi[-1] - xi[0])
        dx_med = float(np.median(np.diff(xi)))
        w_min = 2.0 * np.pi / max(x_span, 1e-8)
        w_max = min(0.8 * np.pi / max(dx_med, 1e-8), 40.0 * w_min)
        n_grid = 1200
        omegas = np.linspace(w_min, max(w_max, w_min * 2.0), n_grid)
        pgram = lombscargle(xi, rc, omegas)
        w_peak = float(omegas[int(np.argmax(pgram))])

        X_per = np.column_stack([np.ones(n_in), np.cos(w_peak * xi), np.sin(w_peak * xi)])
        beta, *_ = np.linalg.lstsq(X_per, ri, rcond=None)
        rss = float(np.sum((ri - X_per @ beta) ** 2))
        tss = float(np.sum(rc**2) + 1e-12)
        r2 = max(0.0, 1.0 - rss / tss)
        f_stat = (r2 / 2.0) / max((1.0 - r2) / max(n_in - 3, 1), 1e-12)
        m_eff = max(1.0, (w_max - w_min) * x_span / (2.0 * np.pi))
        lomb_p = float(min(1.0, m_eff * f_dist.sf(f_stat, 2, max(n_in - 3, 1))))
        lomb_amp = float(np.hypot(beta[1], beta[2]))

        def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
            sa, sb = np.std(a), np.std(b)
            if sa < 1e-10 or sb < 1e-10:
                return 0.0
            return float(np.corrcoef(a, b)[0, 1])

        x_mid = 0.5 * (xi[0] + xi[-1])
        x_half = max(0.5 * (xi[-1] - xi[0]), 1e-8)
        deriv_corr = safe_corr(ri, dfi)
        gain_corr = safe_corr(ri, ((xi - x_mid) / x_half) * yi)

        r_smooth = gaussian_filter1d(ri, sigma=1.5)
        smooth_mad = max(1.4826 * np.median(np.abs(r_smooth - np.median(r_smooth))), 1e-8)
        pk_i = int(np.argmax(np.abs(r_smooth)))
        peak_x = float(xi[pk_i])
        peak_amp = float(r_smooth[pk_i])
        peak_snr = float(abs(peak_amp) / smooth_mad)

        het_x_rho, het_x_p = spearmanr(xi, np.abs(ri))
        het_y_rho, het_y_p = spearmanr(np.abs(yi), np.abs(ri))

        return ResidualDiagnostics(
            n_inliers=n_in,
            outlier_idx=outlier_idx,
            mad_sigma=mad_sigma,
            durbin_watson=dw,
            lag1_autocorr=lag1,
            lomb_omega=w_peak,
            lomb_f_pvalue=lomb_p,
            lomb_amp=lomb_amp,
            deriv_corr=deriv_corr,
            gain_corr=gain_corr,
            peak_x=peak_x,
            peak_amp=peak_amp,
            peak_snr=peak_snr,
            het_x_rho=float(np.nan_to_num(het_x_rho)),
            het_x_p=float(np.nan_to_num(het_x_p, nan=1.0)),
            het_y_rho=float(np.nan_to_num(het_y_rho)),
            het_y_p=float(np.nan_to_num(het_y_p, nan=1.0)),
        )

    # ------------------------------------------------------------------
    # 4. 잔차 시그니처 기반 물리 가설(Event) 자동 제안
    # ------------------------------------------------------------------
    def _propose_events(
        self,
        state: FittedState,
        x: np.ndarray,
        y: np.ndarray,
        round_idx: int,
    ) -> list[DiscoveryEvent]:
        x_min, x_max = float(np.min(x)), float(np.max(x))
        x_span = max(x_max - x_min, 1e-8)
        x_mid = 0.5 * (x_min + x_max)
        x_half = 0.5 * x_span
        y_scale = max(float(np.std(y)), 1e-6)

        r = y - state.y_pred
        inlier = np.ones(x.size, dtype=bool)
        inlier[state.diag.outlier_idx] = False
        xi, ri = x[inlier], r[inlier]
        existing_kinds = {ev.kind for ev in state.events}

        proposals: list[DiscoveryEvent] = []

        if "x_offset" not in existing_kinds:
            _, eval_dfdx = self._compile_model(state.expr, state.param_specs)
            dfi = eval_dfdx(xi, state.theta)
            denom = float(np.dot(dfi, dfi))
            dx_init = float(np.clip(np.dot(ri, dfi) / (denom + 1e-12), -0.25 * x_span, 0.25 * x_span))
            proposals.append(
                DiscoveryEvent(
                    tag="x_offset",
                    kind="x_offset",
                    params=[ParamSpec("dx0", (-0.3 * x_span, 0.3 * x_span), init=dx_init, origin="x_offset")],
                )
            )

        if "gain_drift" not in existing_kinds:
            g_reg = ((xi - x_mid) / x_half) * state.y_pred[inlier]
            g_init = float(np.clip(np.dot(ri, g_reg) / (np.dot(g_reg, g_reg) + 1e-12), -0.8, 0.8))
            proposals.append(
                DiscoveryEvent(
                    tag="gain_drift",
                    kind="gain_drift",
                    params=[ParamSpec("g_drift", (-1.0, 1.0), init=g_init, origin="gain_drift")],
                )
            )

        p_syms = [sp.Symbol(p.name, real=True) for p in state.param_specs]
        has_free_const = any(sp.simplify(sp.diff(state.expr, ps) - 1) == 0 for ps in p_syms)
        if not has_free_const and "const_offset" not in existing_kinds:
            c_init = float(np.median(ri))
            proposals.append(
                DiscoveryEvent(
                    tag="const_offset",
                    kind="const_offset",
                    params=[ParamSpec("c_off", (-3.0 * y_scale, 3.0 * y_scale), init=c_init, origin="const_offset")],
                )
            )

        if "linear_drift" not in existing_kinds:
            xc = xi - x_mid
            d1_init = float(np.dot(ri, xc) / (np.dot(xc, xc) + 1e-12))
            lim = 5.0 * y_scale / x_span
            proposals.append(
                DiscoveryEvent(
                    tag="linear_drift",
                    kind="linear_drift",
                    params=[
                        ParamSpec(
                            "d1_drift",
                            (-lim, lim),
                            init=float(np.clip(d1_init, -0.9 * lim, 0.9 * lim)),
                            origin="linear_drift",
                        )
                    ],
                )
            )

        if "quad_drift" not in existing_kinds:
            xc2 = (xi - x_mid) ** 2
            q2_init = float(np.dot(ri, xc2) / (np.dot(xc2, xc2) + 1e-12))
            lim = 10.0 * y_scale / (x_span**2)
            proposals.append(
                DiscoveryEvent(
                    tag="quad_drift",
                    kind="quad_drift",
                    params=[
                        ParamSpec(
                            "q2_drift",
                            (-lim, lim),
                            init=float(np.clip(q2_init, -0.9 * lim, 0.9 * lim)),
                            origin="quad_drift",
                        )
                    ],
                )
            )

        if state.diag.lomb_f_pvalue < 0.25:
            w0 = state.diag.lomb_omega
            dw = max(2.5 * np.pi / x_span, 0.15 * w0)
            w_lo = max(1e-6, w0 - dw)
            w_hi = max(w_lo + 1e-3, w0 + dw)
            X_p = np.column_stack([np.cos(w0 * (xi - x_mid)), np.sin(w0 * (xi - x_mid))])
            ab, *_ = np.linalg.lstsq(X_p, ri, rcond=None)
            a_lim = max(3.0 * y_scale, 4.0 * state.diag.lomb_amp)
            tag = f"periodic_{round_idx}"
            proposals.append(
                DiscoveryEvent(
                    tag=tag,
                    kind="periodic",
                    params=[
                        ParamSpec(f"a_p{round_idx}", (-a_lim, a_lim), init=float(ab[0]), origin=tag),
                        ParamSpec(f"b_p{round_idx}", (-a_lim, a_lim), init=float(ab[1]), origin=tag),
                        ParamSpec(
                            f"w_p{round_idx}",
                            (w_lo, w_hi),
                            init=float(np.clip(w0, w_lo, w_hi)),
                            origin=tag,
                        ),
                    ],
                )
            )

        if state.diag.peak_snr > 2.5:
            tag = f"gaussian_peak_{round_idx}"
            amp_lim = max(3.0 * y_scale, 4.0 * abs(state.diag.peak_amp))
            mu0 = state.diag.peak_x
            mu_pad = 0.15 * x_span
            s_min = max(1.5 * float(np.median(np.diff(np.sort(x)))), 0.015 * x_span)
            s_max = max(s_min * 2.0, 0.30 * x_span)
            s0 = float(np.clip(0.06 * x_span, s_min * 1.1, s_max * 0.9))
            proposals.append(
                DiscoveryEvent(
                    tag=tag,
                    kind="gaussian_peak",
                    params=[
                        ParamSpec(f"A_pk{round_idx}", (-amp_lim, amp_lim), init=state.diag.peak_amp, origin=tag),
                        ParamSpec(
                            f"mu_pk{round_idx}",
                            (max(x_min, mu0 - mu_pad), min(x_max, mu0 + mu_pad)),
                            init=mu0,
                            origin=tag,
                        ),
                        ParamSpec(f"s_pk{round_idx}", (s_min, s_max), init=s0, origin=tag),
                    ],
                )
            )

        if "exp_background" not in existing_kinds:
            tag = "exp_background"
            proposals.append(
                DiscoveryEvent(
                    tag=tag,
                    kind="exp_background",
                    params=[
                        ParamSpec("A_bg", (-3.0 * y_scale, 3.0 * y_scale), init=float(ri[0]), origin=tag),
                        ParamSpec("k_bg", (0.1 / x_span, 10.0 / x_span), init=2.0 / x_span, origin=tag),
                    ],
                )
            )

        return proposals

    # ------------------------------------------------------------------
    # 5. 전체 발견 루프
    # ------------------------------------------------------------------
    def discover(
        self,
        x: np.ndarray,
        y: np.ndarray,
        base_expr: sp.Expr,
        base_params: list[ParamSpec],
        progress_callback: Callable[[str], None] | None = None,
    ) -> tuple[FittedState, FittedState]:
        def log_step(msg: str) -> None:
            self.history.append(msg)
            if progress_callback is not None:
                progress_callback(msg)

        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        x_min, x_max = float(np.min(x)), float(np.max(x))
        x_mid = 0.5 * (x_min + x_max)
        x_half = max(0.5 * (x_max - x_min), 1e-8)
        log_sigma0 = float(np.log(self._estimate_noise_scale(x, y)))

        self.history.clear()
        if progress_callback is not None:
            progress_callback("Round 0: 초기 이론식 단독 피팅 중...")

        init_state = self._fit_state(base_expr, [], base_params, x, y, log_sigma0)
        cur_state = init_state
        log_step(
            f"[Round 0: Base] LogEvid={cur_state.log_evidence:.2f}, CV_ELPD={cur_state.cv_elpd:.2f}, "
            f"DW={cur_state.diag.durbin_watson:.2f}, Outliers={len(cur_state.diag.outlier_idx)}"
        )

        # 1단계: 전방 수식 역추적
        for rd in range(1, self.max_rounds + 1):
            if progress_callback is not None:
                progress_callback(f"Round {rd}/{self.max_rounds}: 숨겨진 물리 항 후보 검증 중...")
            proposals = self._propose_events(cur_state, x, y, rd)
            best_cand: tuple[DiscoveryEvent, FittedState, float] | None = None

            for ev in proposals:
                cand_events = cur_state.events + [ev]
                cand_expr, cand_params = self._build_ast(
                    base_expr, base_params, cand_events, x_mid, x_half, x_min
                )
                warm = np.concatenate(
                    [
                        cur_state.theta,
                        np.array([p.init if p.init is not None else 0.5 * sum(p.bounds) for p in ev.params]),
                    ]
                )
                cand_state = self._fit_state(
                    cand_expr, cand_events, cand_params, x, y, log_sigma0, warm_theta=warm
                )

                d_evid = cand_state.log_evidence - cur_state.log_evidence
                d_elpd = cand_state.cv_elpd - cur_state.cv_elpd
                k_new = len(ev.params)
                deff_gain_ratio = (cand_state.d_eff - cur_state.d_eff) / k_new

                n_old = len(cur_state.param_specs)
                C = np.abs(cand_state.corr_matrix.copy())
                np.fill_diagonal(C, 0.0)
                max_new_corr = float(np.max(C[n_old:, :]))

                passed = (
                    (d_evid >= self.min_delta_evidence)
                    and (d_elpd >= self.min_delta_elpd)
                    and (max_new_corr <= self.max_param_corr)
                    and (deff_gain_ratio >= self.min_deff_ratio)
                )

                if passed:
                    score = d_evid + d_elpd
                    if best_cand is None or score > best_cand[2]:
                        best_cand = (ev, cand_state, score)

            if best_cand is None:
                log_step(f"[Round {rd}] 추가 수식 채택 없음 -> 구조 탐색 종료 (과적합 차단 완료)")
                break

            ev_win, win_state, _ = best_cand
            log_step(
                f"[Round {rd}: +{ev_win.tag}] dEvid=+{win_state.log_evidence - cur_state.log_evidence:.2f}, "
                f"dELPD=+{win_state.cv_elpd - cur_state.cv_elpd:.2f}, "
                f"d_eff={win_state.d_eff:.1f}/{len(win_state.param_specs)}, DW={win_state.diag.durbin_watson:.2f}"
            )
            cur_state = win_state

        # 2단계: 후방 가지치기
        if len(cur_state.events) > 1 and progress_callback is not None:
            progress_callback("후방 가지치기(Backward Pruning): 중복 항 검증 중...")
        changed = True
        while changed and len(cur_state.events) > 1:
            changed = False
            for idx, ev in enumerate(cur_state.events):
                sub_events = [e for j, e in enumerate(cur_state.events) if j != idx]
                sub_expr, sub_params = self._build_ast(
                    base_expr, base_params, sub_events, x_mid, x_half, x_min
                )
                sub_state = self._fit_state(sub_expr, sub_events, sub_params, x, y, log_sigma0)
                if (
                    sub_state.log_evidence >= cur_state.log_evidence - 1.0
                    and sub_state.cv_elpd >= cur_state.cv_elpd - 0.5
                ):
                    log_step(f"[Backward Prune: -{ev.tag}] 중복 항 제거")
                    cur_state = sub_state
                    changed = True
                    break

        # 3단계: 이분산 계통오차 분리
        if progress_callback is not None:
            progress_callback("이분산(Heteroscedastic) 노이즈 구조 검증 중...")
        x_tilde = (x - x_mid) / x_half
        y_tilde = np.abs(cur_state.y_pred) / (np.std(y) + 1e-8)
        het_state = self._fit_state(
            cur_state.expr,
            cur_state.events,
            cur_state.param_specs,
            x,
            y,
            log_sigma0,
            warm_theta=cur_state.theta,
            heteroscedastic=True,
            x_tilde=x_tilde,
            y_tilde=y_tilde,
        )
        d_evid_het = het_state.log_evidence - cur_state.log_evidence
        d_elpd_het = het_state.cv_elpd - cur_state.cv_elpd
        if d_evid_het >= 3.0 and d_elpd_het >= 1.0:
            log_step(
                f"[Variance Upgrade: Heteroscedastic] dEvid=+{d_evid_het:.2f}, dELPD=+{d_elpd_het:.2f} "
                f"(eta_x={het_state.noise_params[1]:+.3f}, eta_y={het_state.noise_params[2]:+.3f})"
            )
            cur_state = het_state
        else:
            log_step(f"[Variance Check] 동분산(Homoscedastic) 유지 (dEvid={d_evid_het:+.2f})")

        return init_state, cur_state

    # ------------------------------------------------------------------
    # 6. 텍스트 리포트 생성
    # ------------------------------------------------------------------
    def format_report(
        self,
        x: np.ndarray,
        y: np.ndarray,
        init_state: FittedState,
        final_state: FittedState,
    ) -> str:
        lines: list[str] = []
        lines.append("=" * 88)
        lines.append("1. 탐색 히스토리 (Forward Discovery -> Pruning -> Heteroscedastic Check)")
        lines.append("=" * 88)
        for line in self.history:
            lines.append("  " + line)

        lines.append("\n" + "=" * 88)
        lines.append("2. 역추적된 완전 수식 (Symbolic Reconstruction)")
        lines.append("=" * 88)
        lines.append(f"  초기 가정식 f0(x) : {init_state.expr}")
        lines.append(f"  완전 역추적 f(x)  : {final_state.expr}")
        sub_map = {
            sp.Symbol(p.name, real=True): sp.Float(val, 4)
            for p, val in zip(final_state.param_specs, final_state.theta)
        }
        lines.append(f"  수치 대입식 f(x)  : {final_state.expr.subs(sub_map)}")

        lines.append("\n" + "=" * 88)
        lines.append("3. 파라미터 분리 및 편향 복원 (De-biasing & Identifiability)")
        lines.append("=" * 88)
        n_base = len(init_state.param_specs)
        lines.append(
            f"  {'Param':<10} | {'Origin':<14} | {'Initial(Biased)':>15} | {'Final(Debiased)':>21} | {'VIF':>6}"
        )
        lines.append("  " + "-" * 78)
        for i, p in enumerate(final_state.param_specs):
            init_str = f"{init_state.theta[i]:+.4f}" if i < n_base else "(hidden)"
            fin_str = f"{final_state.theta[i]:+.4f} +/- {final_state.theta_std[i]:.4f}"
            lines.append(f"  {p.name:<10} | {p.origin:<14} | {init_str:>15} | {fin_str:>21} | {final_state.vif[i]:6.2f}")

        lines.append("\n" + "=" * 88)
        lines.append("4. 계통오차 및 분산 분해 리포트 (Systematic Error Budget)")
        lines.append("=" * 88)
        inlier = np.ones(x.size, dtype=bool)
        inlier[final_state.diag.outlier_idx] = False
        yi = y[inlier]
        var_tot = max(float(np.var(yi)), 1e-12)
        mse_init = float(np.mean((yi - init_state.y_pred[inlier]) ** 2))
        mse_final = float(np.mean((yi - final_state.y_pred[inlier]) ** 2))
        sys_explained = max(0.0, mse_init - mse_final)

        lines.append(f"  * 인라이어 전체 분산          : {var_tot:.5f} (100.0%)")
        lines.append(
            f"  * 초기 이론식 설명 분산       : {max(0.0, var_tot - mse_init):.5f} "
            f"({100.0 * max(0.0, var_tot - mse_init) / var_tot:.2f}%)"
        )
        lines.append(
            f"  * 숨겨진 계통 물리항 설명분산 : {sys_explained:.5f} ({100.0 * sys_explained / var_tot:.2f}%)"
        )
        lines.append(
            f"  * 잔여 순수 확률 노이즈 MSE   : {mse_final:.5f} ({100.0 * mse_final / var_tot:.2f}%)"
        )
        lines.append(
            f"  * 잔차 최종 진단              : DW={final_state.diag.durbin_watson:.2f}, "
            f"Lag1={final_state.diag.lag1_autocorr:+.2f}, Lomb p={final_state.diag.lomb_f_pvalue:.3f}"
        )
        if final_state.heteroscedastic:
            s0 = np.exp(final_state.noise_params[0])
            ex, ey = final_state.noise_params[1], final_state.noise_params[2]
            lines.append(
                f"  * 이분산 노이즈 구조          : sigma(x) = {s0:.4f} * exp({ex:+.3f}*x_tilde {ey:+.3f}*|y_tilde|)"
            )
        else:
            lines.append(f"  * 동분산 노이즈 크기          : sigma = {np.exp(final_state.noise_params[0]):.4f}")

        lines.append(f"  * 탐지된 이상치/글리치 ({len(final_state.diag.outlier_idx)}개):")
        for idx in final_state.diag.outlier_idx:
            res_i = y[idx] - final_state.y_pred[idx]
            lines.append(
                f"      idx={idx:3d}, x={x[idx]:5.2f}, resid={res_i:+.3f}, "
                f"Student-t 가중치={final_state.weights[idx]:.4f} (자동 억제됨)"
            )
        return "\n".join(lines)


# ======================================================================
# GUI Helper Functions
# ======================================================================
SAFE_SYMPY_LOCALS = {
    "x": sp.Symbol("x", real=True),
    "exp": sp.exp,
    "log": sp.log,
    "ln": sp.log,
    "sqrt": sp.sqrt,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "abs": sp.Abs,
    "pi": sp.pi,
    # 물리 수식에서 흔히 쓰이지만 SymPy 기본 예약어와 충돌하는 문자 보호
    **{k: sp.Symbol(k, real=True) for k in ("N", "S", "C", "Q", "O", "I", "beta", "gamma")},
}

DEMO_PARAM_DEFAULTS = {
    "A": (0.2, 8.0),
    "k": (0.02, 2.0),
    "w": (0.5, 5.0),
    "c": (-3.0, 4.0),
}


def generate_demo_data(seed: int = 2026) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x_data = np.linspace(0.0, 8.0, 140)
    x_mid, x_half = 4.0, 4.0
    x_tilde_true = (x_data - x_mid) / x_half

    dx0_true = 0.22
    y_base_true = 3.0 * np.exp(-0.35 * (x_data + dx0_true)) * np.cos(2.5 * (x_data + dx0_true)) + 1.0
    y_drift_true = 0.18 * (x_data - x_mid)
    y_per_true = 0.35 * np.cos(7.5 * (x_data - x_mid)) - 0.20 * np.sin(7.5 * (x_data - x_mid))

    sigma_true = 0.05 * np.exp(0.8 * x_tilde_true)
    y_obs = y_base_true + y_drift_true + y_per_true + rng.normal(0.0, sigma_true)

    glitch_idx = [15, 42, 71, 98, 125]
    y_obs[glitch_idx] += np.array([2.8, -3.1, 2.5, -2.9, 3.2])
    return pd.DataFrame({"x": x_data, "y": y_obs})


def parse_theory_expr(expr_str: str) -> tuple[sp.Expr, list[str]]:
    expr = sp.sympify(expr_str, locals=SAFE_SYMPY_LOCALS)
    free_syms = sorted(expr.free_symbols, key=lambda s: s.name)
    repl = {s: sp.Symbol(s.name, real=True) for s in free_syms}
    expr = expr.subs(repl)
    names = [s.name for s in free_syms]
    if "x" not in names:
        raise ValueError("수식에 독립변수 `x`가 반드시 포함되어야 합니다.")
    param_names = [n for n in names if n != "x"]
    if not param_names:
        raise ValueError("피팅할 파라미터가 최소 1개 이상 필요합니다.")
    return expr, param_names


def build_fit_and_residual_fig(
    x: np.ndarray,
    y: np.ndarray,
    init_state: FittedState,
    final_state: FittedState,
) -> go.Figure:
    order = np.argsort(x)
    xs, ys = x[order], y[order]
    y_init_s = init_state.y_pred[order]
    y_fin_s = final_state.y_pred[order]
    sig_s = final_state.sigma_vec[order]

    outlier_mask = np.zeros(x.size, dtype=bool)
    outlier_mask[final_state.diag.outlier_idx] = True
    out_s = outlier_mask[order]
    in_s = ~out_s

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.65, 0.35],
        subplot_titles=("관측 데이터 vs 초기 이론식 vs 최종 역추적 모델 (±2σ 노이즈 밴드)", "잔차 비교 (초기 vs 최종)"),
    )

    # ±2σ 불확도 밴드
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([xs, xs[::-1]]),
            y=np.concatenate([y_fin_s + 2.0 * sig_s, (y_fin_s - 2.0 * sig_s)[::-1]]),
            fill="toself",
            fillcolor="rgba(31, 119, 180, 0.16)",
            line=dict(color="rgba(255,255,255,0)"),
            name="최종 ±2σ 밴드",
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )

    # 인라이어 & 이상치
    fig.add_trace(
        go.Scatter(
            x=xs[in_s],
            y=ys[in_s],
            mode="markers",
            name="관측값 (Inliers)",
            marker=dict(size=6, color="#2c3e50", opacity=0.75),
        ),
        row=1,
        col=1,
    )
    if np.any(out_s):
        fig.add_trace(
            go.Scatter(
                x=xs[out_s],
                y=ys[out_s],
                mode="markers",
                name="탐지된 이상치 (Glitch)",
                marker=dict(size=10, color="#e74c3c", symbol="x", line=dict(width=2)),
            ),
            row=1,
            col=1,
        )

    # 초기 vs 최종 피팅 곡선
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=y_init_s,
            mode="lines",
            name="초기 이론식 f0(x)",
            line=dict(color="#95a5a6", width=2, dash="dash"),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=y_fin_s,
            mode="lines",
            name="최종 역추적 f(x)",
            line=dict(color="#1f77b4", width=2.8),
        ),
        row=1,
        col=1,
    )

    # 잔차 패널
    fig.add_trace(
        go.Scatter(
            x=xs[in_s],
            y=(ys - y_init_s)[in_s],
            mode="markers",
            name="초기 잔차 (Inliers)",
            marker=dict(size=5, color="#95a5a6", opacity=0.6),
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=xs[in_s],
            y=(ys - y_fin_s)[in_s],
            mode="markers",
            name="최종 잔차 (Inliers)",
            marker=dict(size=6, color="#1f77b4", opacity=0.85),
        ),
        row=2,
        col=1,
    )
    if np.any(out_s):
        fig.add_trace(
            go.Scatter(
                x=xs[out_s],
                y=(ys - y_fin_s)[out_s],
                mode="markers",
                name="이상치 잔차",
                marker=dict(size=9, color="#e74c3c", symbol="x"),
                showlegend=False,
            ),
            row=2,
            col=1,
        )
    fig.add_hline(y=0.0, line_dash="dot", line_color="#7f8c8d", row=2, col=1)

    fig.update_layout(
        height=680,
        margin=dict(l=20, r=20, t=50, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="right", x=1.0),
        hovermode="x unified",
    )
    fig.update_xaxes(title_text="x", row=2, col=1)
    fig.update_yaxes(title_text="y", row=1, col=1)
    fig.update_yaxes(title_text="Residual (y - f)", row=2, col=1)
    return fig


def build_corr_heatmap(final_state: FittedState) -> go.Figure:
    names = [p.name for p in final_state.param_specs]
    C = final_state.corr_matrix
    fig = go.Figure(
        data=go.Heatmap(
            z=C,
            x=names,
            y=names,
            zmin=-1.0,
            zmax=1.0,
            colorscale="RdBu",
            reversescale=True,
            text=np.round(C, 2),
            texttemplate="%{text}",
            hovertemplate="%{x} vs %{y}: %{z:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title="파라미터 사후 상관행렬 (공선성·식별성 진단)",
        height=420,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


# ======================================================================
# Streamlit UI
# ======================================================================
def main() -> None:
    st.set_page_config(
        page_title="Symbolic Physics Discoverer",
        page_icon="🔬",
        layout="wide",
    )

    st.title("🔬 Symbolic Physics Discoverer")
    st.caption(
        "초기 이론식과 실험 데이터를 입력하면 숨겨진 계통오차(축 영점 오차·드리프트·주기 간섭·국소 피크·이분산·이상치)를 "
        "자동으로 역추적하고 원래 물리 파라미터의 편향을 복원합니다."
    )

    # ------------------------------------------------------------------
    # Sidebar: 데이터 입력 및 알고리즘 하이퍼파라미터
    # ------------------------------------------------------------------
    with st.sidebar:
        st.header("1. 데이터 입력")
        data_source = st.radio(
            "입력 방식 선택",
            ["내장 데모 (5종 계통오차)", "CSV / TXT 파일 업로드", "표 데이터 직접 붙여넣기"],
            index=0,
        )

        df_raw: pd.DataFrame | None = None
        if data_source == "내장 데모 (5종 계통오차)":
            demo_seed = st.number_input("데모 랜덤 시드", min_value=0, max_value=999999, value=2026, step=1)
            df_raw = generate_demo_data(int(demo_seed))
            st.info(
                "주입된 실제 숨김 오차:\n"
                "• 영점 오차 `dx0 = +0.22`\n"
                "• 선형 드리프트 `+0.18*(x-4)`\n"
                "• 주기 간섭 `w = 7.5`\n"
                "• 이분산 노이즈 `exp(0.8*x_tilde)`\n"
                "• 글리치 이상치 5개"
            )
        elif data_source == "CSV / TXT 파일 업로드":
            uploaded = st.file_uploader("CSV 또는 공백/탭 구분 TXT 파일", type=["csv", "txt", "dat"])
            sep_opt = st.selectbox("구분자", ["자동 감지", "쉼표 (,)", "탭 (\\t)", "공백"])
            if uploaded is not None:
                try:
                    if sep_opt == "자동 감지":
                        df_raw = pd.read_csv(uploaded, sep=None, engine="python")
                    elif sep_opt == "쉼표 (,)":
                        df_raw = pd.read_csv(uploaded, sep=",")
                    elif sep_opt == "탭 (\\t)":
                        df_raw = pd.read_csv(uploaded, sep="\t")
                    else:
                        df_raw = pd.read_csv(uploaded, sep=r"\s+")
                except Exception as e:
                    st.error(f"파일 읽기 실패: {e}")
        else:
            pasted = st.text_area(
                "x, y 열을 붙여넣으세요 (헤더 포함/미포함 모두 가능)",
                height=160,
                placeholder="0.0, 2.51\n0.1, 2.34\n0.2, 2.01",
            )
            if pasted.strip():
                try:
                    df_try = pd.read_csv(io.StringIO(pasted), sep=r"[\s,;]+", engine="python", header=None)
                    # 첫 행이 숫자가 아니면 헤더로 재파싱
                    first_vals = pd.to_numeric(df_try.iloc[0], errors="coerce")
                    if first_vals.isna().any():
                        df_raw = pd.read_csv(io.StringIO(pasted), sep=r"[\s,;]+", engine="python")
                    else:
                        df_try.columns = [f"col_{i}" for i in range(df_try.shape[1])]
                        df_raw = df_try
                except Exception as e:
                    st.error(f"텍스트 파싱 실패: {e}")

        x_arr: np.ndarray | None = None
        y_arr: np.ndarray | None = None
        if df_raw is not None and df_raw.shape[1] >= 2:
            cols = list(df_raw.columns)
            c1, c2 = st.columns(2)
            x_col = c1.selectbox("x 열", cols, index=0)
            y_col = c2.selectbox("y 열", cols, index=1)
            df_num = pd.DataFrame(
                {
                    "x": pd.to_numeric(df_raw[x_col], errors="coerce"),
                    "y": pd.to_numeric(df_raw[y_col], errors="coerce"),
                }
            ).dropna()
            x_arr = df_num["x"].to_numpy(dtype=float)
            y_arr = df_num["y"].to_numpy(dtype=float)
            st.caption(f"유효 데이터 포인트: **{len(x_arr)}개**")

        st.divider()
        st.header("2. 탐색 옵션")
        with st.expander("고급 하이퍼파라미터 설정", expanded=False):
            nu = st.slider("Student-t 자유도 (ν)", 1.5, 30.0, 4.0, 0.5)
            sobol_pow = st.slider("Sobol 표본 수 (2^m)", 4, 9, 7, 1, help="값이 클수록 전역 탐색 정밀도가 올라가지만 느려집니다.")
            top_k = st.slider("멀티스타트 후보 수 (top_k)", 2, 12, 6, 1)
            n_folds = st.slider("K-Fold 교차검증 수", 3, 10, 5, 1)
            max_rounds = st.slider("최대 전방 탐색 라운드", 1, 8, 6, 1)
            min_delta_evidence = st.number_input("최소 Δ Log-Evidence", 0.5, 20.0, 4.0, 0.5)
            min_delta_elpd = st.number_input("최소 Δ CV-ELPD", 0.1, 20.0, 1.5, 0.5)
            max_param_corr = st.slider("최대 허용 파라미터 상관", 0.70, 0.99, 0.96, 0.01)
            min_deff_ratio = st.slider("최소 신규 유효 자유도 비율", 0.10, 0.95, 0.55, 0.05)
            seed = st.number_input("탐색 시드", 0, 999999, 42, 1)

    # ------------------------------------------------------------------
    # Main Area: 초기 이론식 & 파라미터 경계 설정
    # ------------------------------------------------------------------
    col_expr, col_preview = st.columns([1.25, 1.0], gap="large")

    with col_expr:
        st.subheader("초기 이론식 설정")
        expr_str = st.text_input(
            "초기 이론식 f₀(x) (SymPy 문법, 독립변수 `x` 사용)",
            value="A * exp(-k * x) * cos(w * x) + c",
            help="사용 가능 함수: exp, log, sqrt, sin, cos, tan, sinh, cosh, tanh, abs, pi",
        )

        parsed_ok = False
        base_expr: sp.Expr | None = None
        param_names: list[str] = []
        try:
            base_expr, param_names = parse_theory_expr(expr_str)
            st.latex(r"f_0(x) = " + sp.latex(base_expr))
            parsed_ok = True
        except Exception as e:
            st.error(f"수식 파싱 오류: {e}")

        param_specs: list[ParamSpec] = []
        if parsed_ok:
            key_sig = tuple(param_names)
            if st.session_state.get("param_sig") != key_sig:
                rows = []
                for name in param_names:
                    lo_d, hi_d = DEMO_PARAM_DEFAULTS.get(name, (-10.0, 10.0))
                    rows.append({"name": name, "lower": float(lo_d), "upper": float(hi_d), "init": np.nan})
                st.session_state["param_df"] = pd.DataFrame(rows)
                st.session_state["param_sig"] = key_sig

            st.markdown("**파라미터 탐색 범위 (`init`은 비워두면 자동 탐색)**")
            edited_df = st.data_editor(
                st.session_state["param_df"],
                hide_index=True,
                use_container_width=True,
                disabled=["name"],
                column_config={
                    "name": st.column_config.TextColumn("파라미터"),
                    "lower": st.column_config.NumberColumn("하한 (lower)", format="%.4g"),
                    "upper": st.column_config.NumberColumn("상한 (upper)", format="%.4g"),
                    "init": st.column_config.NumberColumn("초기값 (선택)", format="%.4g"),
                },
                key="param_editor",
            )

            bounds_valid = True
            for _, row in edited_df.iterrows():
                lo_v, hi_v = float(row["lower"]), float(row["upper"])
                if not (np.isfinite(lo_v) and np.isfinite(hi_v)) or lo_v >= hi_v:
                    bounds_valid = False
                    st.error(f"`{row['name']}`의 하한({lo_v})은 상한({hi_v})보다 작아야 합니다.")
                init_v = None if pd.isna(row["init"]) else float(row["init"])
                param_specs.append(ParamSpec(str(row["name"]), (lo_v, hi_v), init=init_v, origin="base"))

    with col_preview:
        st.subheader("입력 데이터 미리보기")
        if x_arr is not None and y_arr is not None and len(x_arr) > 0:
            fig_pre = go.Figure(
                go.Scatter(x=x_arr, y=y_arr, mode="markers", marker=dict(size=6, color="#2c3e50"))
            )
            fig_pre.update_layout(
                height=310,
                margin=dict(l=15, r=15, t=15, b=30),
                xaxis_title="x",
                yaxis_title="y",
            )
            st.plotly_chart(fig_pre, use_container_width=True)
        else:
            st.warning("좌측 사이드바에서 데이터를 선택하거나 업로드하세요.")

    # ------------------------------------------------------------------
    # 실행 버튼
    # ------------------------------------------------------------------
    can_run = (
        parsed_ok
        and bounds_valid
        and x_arr is not None
        and y_arr is not None
        and len(x_arr) >= max(15, n_folds * 3)
    )
    if x_arr is not None and len(x_arr) < max(15, n_folds * 3):
        st.warning(f"교차검증 및 잔차 진단을 위해 최소 {max(15, n_folds * 3)}개 이상의 데이터 포인트가 필요합니다.")

    run_btn = st.button("🚀 숨겨진 물리항 역추적 실행", type="primary", disabled=not can_run, use_container_width=True)

    if run_btn and base_expr is not None and x_arr is not None and y_arr is not None:
        discoverer = SymbolicPhysicsDiscoverer(
            nu=nu,
            sobol_pow=sobol_pow,
            top_k=top_k,
            n_folds=n_folds,
            min_delta_evidence=min_delta_evidence,
            min_delta_elpd=min_delta_elpd,
            max_param_corr=max_param_corr,
            min_deff_ratio=min_deff_ratio,
            max_rounds=max_rounds,
            seed=int(seed),
        )

        with st.status("수식 역추적 및 계통오차 분석 진행 중...", expanded=True) as status:
            def on_progress(msg: str) -> None:
                st.write(msg)

            init_state, final_state = discoverer.discover(
                x_arr, y_arr, base_expr, param_specs, progress_callback=on_progress
            )
            status.update(label="분석 완료!", state="complete", expanded=False)

        report_txt = discoverer.format_report(x_arr, y_arr, init_state, final_state)
        st.session_state["last_result"] = {
            "x": x_arr,
            "y": y_arr,
            "init_state": init_state,
            "final_state": final_state,
            "history": list(discoverer.history),
            "report_txt": report_txt,
        }

    # ------------------------------------------------------------------
    # 분석 결과 대시보드
    # ------------------------------------------------------------------
    if "last_result" in st.session_state:
        res = st.session_state["last_result"]
        x_r: np.ndarray = res["x"]
        y_r: np.ndarray = res["y"]
        init_st: FittedState = res["init_state"]
        fin_st: FittedState = res["final_state"]

        st.divider()
        st.header("📊 역추적 분석 결과")

        # KPI 요약 카드
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric(
            "Log-Evidence",
            f"{fin_st.log_evidence:.2f}",
            f"{fin_st.log_evidence - init_st.log_evidence:+.2f}",
        )
        m2.metric(
            "K-Fold CV ELPD",
            f"{fin_st.cv_elpd:.2f}",
            f"{fin_st.cv_elpd - init_st.cv_elpd:+.2f}",
        )
        m3.metric("유효 자유도 (d_eff)", f"{fin_st.d_eff:.2f} / {len(fin_st.param_specs)}")
        m4.metric("잔차 Durbin-Watson", f"{fin_st.diag.durbin_watson:.2f}", help="2.0에 가까울수록 잔차 자기상관 없음")
        m5.metric("탐지된 이상치", f"{len(fin_st.diag.outlier_idx)}개", "이분산" if fin_st.heteroscedastic else "동분산")

        # 역추적 수식 LaTeX 표시
        st.subheader("1. 역추적된 완전 수식")
        sub_map = {
            sp.Symbol(p.name, real=True): sp.Float(val, 4)
            for p, val in zip(fin_st.param_specs, fin_st.theta)
        }
        st.markdown("**기호 수식 $f(x)$**")
        st.latex(r"f(x) = " + sp.latex(fin_st.expr))
        st.markdown("**수치 대입식**")
        st.latex(r"f(x) \approx " + sp.latex(fin_st.expr.subs(sub_map)))
        st.code(f"SymPy 표현식: {fin_st.expr}", language="python")

        # 탭별 상세 시각화 및 리포트
        tab_plot, tab_param, tab_budget, tab_report = st.tabs(
            ["📈 피팅 & 잔차 그래프", "🧮 파라미터 편향 복원 & 상관", "⚖️ 계통오차·이상치 분해", "📝 전체 리포트 & 다운로드"]
        )

        with tab_plot:
            st.plotly_chart(build_fit_and_residual_fig(x_r, y_r, init_st, fin_st), use_container_width=True)

        with tab_param:
            n_base = len(init_st.param_specs)
            param_rows = []
            for i, p in enumerate(fin_st.param_specs):
                param_rows.append(
                    {
                        "Param": p.name,
                        "Origin": p.origin,
                        "Initial (Biased)": f"{init_st.theta[i]:+.5f}" if i < n_base else "(hidden)",
                        "Final (Debiased)": f"{fin_st.theta[i]:+.5f}",
                        "Std (±)": f"{fin_st.theta_std[i]:.5f}",
                        "VIF": round(float(fin_st.vif[i]), 2),
                    }
                )
            st.dataframe(pd.DataFrame(param_rows), use_container_width=True, hide_index=True)
            st.plotly_chart(build_corr_heatmap(fin_st), use_container_width=True)

        with tab_budget:
            inlier = np.ones(x_r.size, dtype=bool)
            inlier[fin_st.diag.outlier_idx] = False
            yi = y_r[inlier]
            var_tot = max(float(np.var(yi)), 1e-12)
            mse_init = float(np.mean((yi - init_st.y_pred[inlier]) ** 2))
            mse_fin = float(np.mean((yi - fin_st.y_pred[inlier]) ** 2))
            base_exp = max(0.0, var_tot - mse_init)
            sys_exp = max(0.0, mse_init - mse_fin)

            b_df = pd.DataFrame(
                [
                    {"항목": "초기 이론식 설명 분산", "분산값": base_exp, "비율 (%)": 100.0 * base_exp / var_tot},
                    {"항목": "숨겨진 계통 물리항 설명 분산", "분산값": sys_exp, "비율 (%)": 100.0 * sys_exp / var_tot},
                    {"항목": "잔여 순수 확률 노이즈 MSE", "분산값": mse_fin, "비율 (%)": 100.0 * mse_fin / var_tot},
                ]
            )
            st.dataframe(b_df, use_container_width=True, hide_index=True)

            if fin_st.heteroscedastic:
                s0 = np.exp(fin_st.noise_params[0])
                ex, ey = fin_st.noise_params[1], fin_st.noise_params[2]
                st.success(
                    f"**이분산 노이즈 채택:** $\\sigma(x) = {s0:.4f} \\cdot \\exp({ex:+.3f}\\tilde{{x}} {ey:+.3f}|\\tilde{{y}}|)$"
                )
            else:
                st.info(f"**동분산 노이즈 유지:** $\\sigma = {np.exp(fin_st.noise_params[0]):.4f}$")

            st.markdown(f"**탐지된 이상치 / 글리치 ({len(fin_st.diag.outlier_idx)}개)**")
            if len(fin_st.diag.outlier_idx) > 0:
                out_rows = [
                    {
                        "index": int(idx),
                        "x": float(x_r[idx]),
                        "y_obs": float(y_r[idx]),
                        "y_pred": float(fin_st.y_pred[idx]),
                        "residual": float(y_r[idx] - fin_st.y_pred[idx]),
                        "Student-t 가중치": round(float(fin_st.weights[idx]), 4),
                    }
                    for idx in fin_st.diag.outlier_idx
                ]
                st.dataframe(pd.DataFrame(out_rows), use_container_width=True, hide_index=True)
            else:
                st.write("탐지된 이상치가 없습니다.")

        with tab_report:
            st.markdown("**탐색 히스토리**")
            st.code("\n".join(res["history"]), language="text")
            st.markdown("**전체 리포트 전문**")
            st.code(res["report_txt"], language="text")

            out_csv_df = pd.DataFrame(
                {
                    "x": x_r,
                    "y_obs": y_r,
                    "y_init_pred": init_st.y_pred,
                    "y_final_pred": fin_st.y_pred,
                    "resid_init": y_r - init_st.y_pred,
                    "resid_final": y_r - fin_st.y_pred,
                    "sigma_est": fin_st.sigma_vec,
                    "student_t_weight": fin_st.weights,
                    "is_outlier": np.isin(np.arange(x_r.size), fin_st.diag.outlier_idx),
                }
            )
            dl1, dl2 = st.columns(2)
            dl1.download_button(
                "📄 텍스트 리포트 다운로드 (.txt)",
                data=res["report_txt"].encode("utf-8"),
                file_name="symbolic_discovery_report.txt",
                mime="text/plain",
                use_container_width=True,
            )
            dl2.download_button(
                "📊 피팅·잔차 결과 데이터 다운로드 (.csv)",
                data=out_csv_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="symbolic_discovery_results.csv",
                mime="text/csv",
                use_container_width=True,
            )


if __name__ == "__main__":
    main()
