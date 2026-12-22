from __future__ import annotations

import io
import re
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
# Engineering Number Parsing & Formatting Utilities
# ======================================================================
SI_PREFIX_MULT = {
    "G": 1e9,
    "M": 1e6,
    "k": 1e3,
    "K": 1e3,
    "m": 1e-3,
    "u": 1e-6,
    "µ": 1e-6,
    "μ": 1e-6,
    "n": 1e-9,
    "p": 1e-12,
    "f": 1e-15,
}
_ENG_PATTERN = re.compile(r"^([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*([GMkKmuµμnpf])$")


def parse_eng_number(val: object, field_label: str = "값") -> float | None:
    """숫자, 과학적 표기(1e-6), 공학 접두사(10m, 1u, 4.7k) 파싱. 비어있으면 None."""
    if val is None:
        return None
    if isinstance(val, (int, float, np.number)):
        fv = float(val)
        return fv if np.isfinite(fv) else None

    s = str(val).strip()
    if not s or s.lower() in {"nan", "none", "auto", "-"}:
        return None
    s_clean = s.replace(",", "").replace(" ", "")
    try:
        fv = float(s_clean)
        if not np.isfinite(fv):
            raise ValueError
        return fv
    except ValueError:
        pass

    m = _ENG_PATTERN.match(s_clean)
    if m:
        base = float(m.group(1))
        mult = SI_PREFIX_MULT[m.group(2)]
        return base * mult
    raise ValueError(f"{field_label} '{val}'을(를) 숫자로 해석할 수 없습니다. (예: 100, 1e-6, 10m, 1u, 4.7k)")


def fmt_num(val: float | None, sig: int = 5, signed: bool = False) -> str:
    """소자 단위(1e-9 ~ 1e9)에서 0.00000 잘림 없이 유효숫자 기반으로 포맷"""
    if val is None or not np.isfinite(val):
        return "-"
    if val == 0.0:
        return "0"
    sign_prefix = "+" if (signed and val > 0) else ""
    av = abs(val)
    if av < 1e-3 or av >= 1e5:
        return f"{sign_prefix}{val:.{max(sig - 1, 1)}e}"
    return f"{sign_prefix}{val:.{sig}g}"


# ======================================================================
# Core Engine: SymbolicPhysicsDiscoverer
# ======================================================================
@dataclass
class ComponentSpec:
    """GUI에서 입력받는 이론식 소자(파라미터) 스펙 명세"""
    name: str
    nominal: float | None = None
    tol_pct: float | None = None
    unit: str = ""
    lower: float | None = None
    upper: float | None = None
    init: float | None = None
    fixed: bool = False


@dataclass
class ParamSpec:
    name: str
    bounds: tuple[float, float]
    init: float | None = None
    origin: str = "base"
    nominal: float | None = None
    tol_pct: float | None = None
    unit: str = ""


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


@dataclass
class DiscoveryStage:
    """단계별 제거(보정) 과정의 단일 스냅샷"""
    step_idx: int
    label: str
    added_tag: str | None
    description: str
    state: FittedState


def auto_bounds_from_spec(spec: ComponentSpec) -> tuple[float, float]:
    """소자 스펙(Nominal, Tolerance)을 기준으로 물리적 부호를 보존하는 탐색 범위 자동 생성"""
    if spec.lower is not None and spec.upper is not None:
        return (spec.lower, spec.upper)

    if spec.nominal is not None:
        nom = float(spec.nominal)
        tol_frac = (spec.tol_pct / 100.0) if (spec.tol_pct is not None and spec.tol_pct > 0) else 0.10
        down_span = min(max(6.0 * tol_frac, 0.60), 0.95)
        up_span = max(6.0 * tol_frac, 1.50)

        if nom > 0.0:
            lo_auto = nom * max(0.05, 1.0 - down_span)
            hi_auto = nom * (1.0 + up_span)
        elif nom < 0.0:
            lo_auto = nom * (1.0 + up_span)
            hi_auto = nom * max(0.05, 1.0 - down_span)
        else:
            lo_auto, hi_auto = -10.0, 10.0
    else:
        lo_auto, hi_auto = -10.0, 10.0

    lo = spec.lower if spec.lower is not None else lo_auto
    hi = spec.upper if spec.upper is not None else hi_auto
    return (float(lo), float(hi))


def describe_event_tag(tag: str | None) -> str:
    if tag is None:
        return "초기 이론식 단독 피팅"
    if tag == "x_offset":
        return "축 영점 오차 보정 (x → x + dx₀)"
    if tag == "gain_drift":
        return "이득 선형 드리프트 (Gain Drift)"
    if tag == "const_offset":
        return "상수 베이스라인 오프셋"
    if tag == "linear_drift":
        return "선형 드리프트 (Linear Drift)"
    if tag == "quad_drift":
        return "2차 곡률 드리프트 (Quadratic Drift)"
    if tag.startswith("periodic"):
        return f"주기 간섭 신호 ({tag})"
    if tag.startswith("gaussian_peak"):
        return f"국소 가우시안 피크 ({tag})"
    if tag == "exp_background":
        return "지수 감쇠 배경항"
    if tag == "heteroscedastic":
        return "이분산 노이즈 구조 σ(x) 반영"
    return tag


def eval_symbolic_expr(expr: sp.Expr, x_arr: np.ndarray, val_map: dict[str, float]) -> np.ndarray:
    """임의의 파라미터 딕셔너리를 대입하여 SymPy 수식을 수치 평가"""
    sub_dict = {sp.Symbol(k, real=True): float(v) for k, v in val_map.items()}
    e_sub = expr.subs(sub_dict)
    fn = sp.lambdify(sp.Symbol("x", real=True), e_sub, modules="numpy")
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        out = np.broadcast_to(np.asarray(fn(x_arr), dtype=float), x_arr.shape).copy()
    return out


class SymbolicPhysicsDiscoverer:
    """
    소자 스펙 오차 분석 + 숨겨진 물리 계통오차 분리 + 완전 수식 역추적 엔진
    - 기본 소자 파라미터: 극약 정칙화(base_prior_lam)로 데이터 기반 비편향 최적값 추정
    - 추가 계통오차 항: Empirical Bayes(Laplace Evidence) + K-Fold CV ELPD로 과적합 차단
    - Fisher 정보행렬 기반 식별성·공선성(VIF, 상관, d_eff) 검증 및 축퇴 진단
    """

    def __init__(
        self,
        nu: float = 4.0,
        sobol_pow: int = 7,
        top_k: int = 6,
        lambda_grid: Sequence[float] = (0.05, 0.25, 1.0, 4.0),
        base_prior_lam: float = 1e-3,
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
        self.base_prior_lam = float(base_prior_lam)
        self.n_folds = int(n_folds)
        self.min_delta_evidence = float(min_delta_evidence)
        self.min_delta_elpd = float(min_delta_elpd)
        self.max_param_corr = float(max_param_corr)
        self.min_deff_ratio = float(min_deff_ratio)
        self.max_rounds = int(max_rounds)
        self.seed = int(seed)

        self.x_sym = sp.Symbol("x", real=True)
        self.history: list[str] = []
        self.stages: list[DiscoveryStage] = []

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
        y_std = float(np.std(y))
        return float(max(sigma_est, 1e-5 * y_std, 1e-15))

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
        u_prior: np.ndarray,
        lam_vec: np.ndarray,
        log_sigma0: float,
        heteroscedastic: bool = False,
        x_tilde: np.ndarray | None = None,
        y_tilde: np.ndarray | None = None,
    ):
        d = center.size
        nu = self.nu
        tau_s = 2.5
        tau_eta = 1.5
        c0 = gammaln(0.5 * (nu + 1.0)) - gammaln(0.5 * nu) - 0.5 * np.log(np.pi * nu)
        log_s_lo = log_sigma0 - 12.0
        log_s_hi = log_sigma0 + 12.0
        lp_u_const = (
            -0.5 * d * np.log(2.0 * np.pi) + 0.5 * float(np.sum(np.log(lam_vec)))
            if d > 0
            else 0.0
        )

        def fun_and_grad(z: np.ndarray) -> tuple[float, np.ndarray]:
            if d > 0:
                u = z[:d]
                theta = center + half * u
            else:
                u = np.empty(0, dtype=float)
                theta = np.empty(0, dtype=float)

            y_pred, J_theta = eval_f_and_jac(x, theta)
            if not (np.all(np.isfinite(y_pred)) and np.all(np.isfinite(J_theta))):
                return 1e12, np.zeros_like(z)

            r = y - y_pred
            if heteroscedastic:
                l0, ex, ey = z[d], z[d + 1], z[d + 2]
                log_s = np.clip(l0 + ex * x_tilde + ey * y_tilde, log_s_lo, log_s_hi)
            else:
                l0 = z[d]
                log_s = np.full(x.size, np.clip(l0, log_s_lo, log_s_hi))

            s2 = np.exp(2.0 * log_s)
            denom = nu * s2 + r * r
            w = (nu + 1.0) / denom

            ll = np.sum(c0 - log_s - 0.5 * (nu + 1.0) * np.log1p((r * r) / (nu * s2)))
            du = u - u_prior
            lp_u = lp_u_const - 0.5 * float(np.sum(lam_vec * du * du)) if d > 0 else 0.0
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
            if d > 0:
                grad[:d] = -half * (J_theta.T @ (w * r)) + lam_vec * du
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
        is_base = np.array([p.origin == "base" for p in param_specs], dtype=bool)
        if d > 0:
            lo = np.array([p.bounds[0] for p in param_specs], dtype=float)
            hi = np.array([p.bounds[1] for p in param_specs], dtype=float)
            center = 0.5 * (lo + hi)
            half = 0.5 * (hi - lo)
            u_prior = np.array(
                [
                    np.clip((p.nominal - c) / h, -0.98, 0.98)
                    if (p.origin == "base" and p.nominal is not None)
                    else 0.0
                    for p, c, h in zip(param_specs, center, half)
                ],
                dtype=float,
            )
        else:
            center = np.empty(0, dtype=float)
            half = np.empty(0, dtype=float)
            u_prior = np.empty(0, dtype=float)

        eval_f_and_jac, eval_dfdx = self._compile_model(expr, param_specs)

        noise_bounds = [(log_sigma0 - 6.0, log_sigma0 + 6.0)]
        noise_init = [log_sigma0]
        if heteroscedastic:
            noise_bounds += [(-3.0, 3.0), (-3.0, 3.0)]
            noise_init += [0.0, 0.0]
        z_bounds = [(-1.0, 1.0)] * d + noise_bounds

        has_sys = bool(np.any(~is_base))
        lam_candidates = self.lambda_grid if has_sys else (self.base_prior_lam,)

        def make_lam_vec(lam_sys: float) -> np.ndarray:
            if d == 0:
                return np.empty(0, dtype=float)
            return np.where(is_base, self.base_prior_lam, lam_sys)

        if d > 0:
            init_u_list: list[np.ndarray] = []
            if warm_theta is not None and warm_theta.size == d:
                u_warm = np.clip((warm_theta - center) / half, -0.95, 0.95)
                init_u_list.append(u_warm)
            else:
                u_warm = None

            spec_init = np.array(
                [
                    p.init
                    if p.init is not None
                    else (p.nominal if p.nominal is not None else c)
                    for p, c in zip(param_specs, center)
                ],
                dtype=float,
            )
            u_spec = np.clip((spec_init - center) / half, -0.95, 0.95)
            init_u_list.append(u_spec)

            sampler = qmc.Sobol(d=d, scramble=True, seed=self.seed)
            U_sobol = 2.0 * sampler.random_base2(m=self.sobol_pow) - 1.0

            if u_warm is not None:
                rng_loc = np.random.default_rng(self.seed + d)
                n_hyb = min(32, U_sobol.shape[0])
                U_hybrid = U_sobol[:n_hyb].copy()
                U_hybrid = np.clip(
                    u_warm[None, :] + rng_loc.normal(0.0, 0.15, size=(n_hyb, d)), -0.95, 0.95
                )
                U_pool = np.vstack([np.asarray(init_u_list), U_hybrid, U_sobol])
            else:
                U_pool = np.vstack([np.asarray(init_u_list), U_sobol])

            base_lam = lam_candidates[min(1, len(lam_candidates) - 1)]
            base_fg = self._make_obj_and_grad(
                eval_f_and_jac,
                x,
                y,
                center,
                half,
                u_prior,
                make_lam_vec(base_lam),
                log_sigma0,
                heteroscedastic,
                x_tilde,
                y_tilde,
            )
            scores = np.array([base_fg(np.concatenate([u, noise_init]))[0] for u in U_pool])
            top_idx = np.argsort(scores)[: min(self.top_k, U_pool.shape[0])]
            starts = [np.concatenate([U_pool[i], noise_init]) for i in top_idx]
            if u_warm is not None:
                starts.insert(0, np.concatenate([u_warm, noise_init]))
            starts.insert(0, np.concatenate([u_spec, noise_init]))
        else:
            starts = [np.array(noise_init, dtype=float)]

        best_pack = None
        D_total = d + len(noise_init)
        for lam in lam_candidates:
            lam_vec = make_lam_vec(lam)
            fg = self._make_obj_and_grad(
                eval_f_and_jac,
                x,
                y,
                center,
                half,
                u_prior,
                lam_vec,
                log_sigma0,
                heteroscedastic,
                x_tilde,
                y_tilde,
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
            eigvals_safe = np.maximum(eigvals, 1e-6)

            log_det_H = float(np.sum(np.log(eigvals_safe)))
            log_evid = float(-best_res.fun + 0.5 * D_total * np.log(2.0 * np.pi) - 0.5 * log_det_H)

            if d > 0:
                H_data_u = H[:d, :d] - np.diag(lam_vec)
                inv_sqrt_lam = 1.0 / np.sqrt(lam_vec)
                H_scaled = (H_data_u * inv_sqrt_lam[:, None]) * inv_sqrt_lam[None, :]
                alpha_tilde = np.maximum(np.linalg.eigvalsh(0.5 * (H_scaled + H_scaled.T)), 0.0)
                d_eff = float(np.sum(alpha_tilde / (alpha_tilde + 1.0)))
                cov_z = (eigvecs / eigvals_safe) @ eigvecs.T
                cov_u = cov_z[:d, :d]
            else:
                d_eff = 0.0
                cov_u = np.zeros((0, 0), dtype=float)

            if best_pack is None or log_evid > best_pack["log_evid"]:
                best_pack = {
                    "lam": lam,
                    "lam_vec": lam_vec,
                    "z_map": z_map,
                    "cov_u": cov_u,
                    "log_evid": log_evid,
                    "d_eff": d_eff,
                }

        z_map = best_pack["z_map"]
        u_map = z_map[:d]
        noise_params = z_map[d:]
        lam_best = best_pack["lam"]
        lam_vec_best = best_pack["lam_vec"]
        cov_u = best_pack["cov_u"]

        if d > 0:
            theta_map = center + half * u_map
            theta_std = half * np.sqrt(np.maximum(np.diag(cov_u), 0.0))
            std_u = np.sqrt(np.maximum(np.diag(cov_u), 1e-18))
            corr_mat = np.clip(cov_u / np.outer(std_u, std_u), -1.0, 1.0)
            np.fill_diagonal(corr_mat, 1.0)
            vif = np.maximum(np.diag(np.linalg.pinv(corr_mat)), 1.0)
        else:
            theta_map = np.empty(0, dtype=float)
            theta_std = np.empty(0, dtype=float)
            corr_mat = np.zeros((0, 0), dtype=float)
            vif = np.empty(0, dtype=float)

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
                    u_prior,
                    lam_vec_best,
                    log_sigma0,
                    heteroscedastic,
                    None if x_tilde is None else x_tilde[tr],
                    None if y_tilde is None else y_tilde[tr],
                )
                inits_f = [z_map, np.clip(z_map + rng.normal(0.0, 0.08, size=D_total), lo_z, hi_z)]
                res_f = min(
                    (minimize(fg_tr, z0, method="L-BFGS-B", jac=True, bounds=z_bounds) for z0 in inits_f),
                    key=lambda r: r.fun,
                )
                th_f = center + half * res_f.x[:d] if d > 0 else np.empty(0, dtype=float)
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
        irls_w_rel = irls_w / (np.max(irls_w) + 1e-30)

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

    def refit_subset(
        self,
        x: np.ndarray,
        y: np.ndarray,
        base_expr: sp.Expr,
        base_params: list[ParamSpec],
        selected_events: list[DiscoveryEvent],
        heteroscedastic: bool = False,
        run_cv: bool = True,
    ) -> FittedState:
        """사용자가 선택한 계통오차/물리항 부분집합만으로 모델 재피팅"""
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        x_min, x_max = float(np.min(x)), float(np.max(x))
        x_mid = 0.5 * (x_min + x_max)
        x_half = max(0.5 * (x_max - x_min), 1e-15)
        log_sigma0 = float(np.log(self._estimate_noise_scale(x, y)))

        expr, params = self._build_ast(base_expr, base_params, selected_events, x_mid, x_half, x_min)
        homo_state = self._fit_state(
            expr, selected_events, params, x, y, log_sigma0, heteroscedastic=False, run_cv=run_cv
        )
        if not heteroscedastic:
            return homo_state

        x_tilde = (x - x_mid) / x_half
        y_tilde = np.abs(homo_state.y_pred) / max(float(np.std(y)), 1e-15)
        return self._fit_state(
            expr,
            selected_events,
            params,
            x,
            y,
            log_sigma0,
            warm_theta=homo_state.theta,
            heteroscedastic=True,
            x_tilde=x_tilde,
            y_tilde=y_tilde,
            run_cv=run_cv,
        )

    # ------------------------------------------------------------------
    # 3. 잔차 구조 정밀 진단 (미세 단위 스케일 불변화)
    # ------------------------------------------------------------------
    @staticmethod
    def _diagnose_residuals(
        x: np.ndarray, y_pred: np.ndarray, r: np.ndarray, dfdx: np.ndarray
    ) -> ResidualDiagnostics:
        order = np.argsort(x)
        xs, ys, rs, dfs = x[order], y_pred[order], r[order], dfdx[order]

        med_r = np.median(rs)
        mad_sigma = float(max(1.4826 * np.median(np.abs(rs - med_r)), 1e-15))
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

        dw = float(np.sum(np.diff(ri) ** 2) / (np.sum(ri**2) + 1e-30))
        rc = ri - np.mean(ri)
        lag1 = float(np.dot(rc[:-1], rc[1:]) / (np.dot(rc, rc) + 1e-30)) if n_in > 3 else 0.0

        x_span = float(xi[-1] - xi[0])
        dx_med = float(np.median(np.diff(xi)))
        w_min = 2.0 * np.pi / max(x_span, 1e-15)
        w_max = min(0.8 * np.pi / max(dx_med, 1e-15), 40.0 * w_min)
        n_grid = 1200
        omegas = np.linspace(w_min, max(w_max, w_min * 2.0), n_grid)
        pgram = lombscargle(xi, rc, omegas)
        w_peak = float(omegas[int(np.argmax(pgram))])

        X_per = np.column_stack([np.ones(n_in), np.cos(w_peak * xi), np.sin(w_peak * xi)])
        beta, *_ = np.linalg.lstsq(X_per, ri, rcond=None)
        rss = float(np.sum((ri - X_per @ beta) ** 2))
        tss = float(np.sum(rc**2) + 1e-30)
        r2 = max(0.0, 1.0 - rss / tss)
        f_stat = (r2 / 2.0) / max((1.0 - r2) / max(n_in - 3, 1), 1e-30)
        m_eff = max(1.0, (w_max - w_min) * x_span / (2.0 * np.pi))
        lomb_p = float(min(1.0, m_eff * f_dist.sf(f_stat, 2, max(n_in - 3, 1))))
        lomb_amp = float(np.hypot(beta[1], beta[2]))

        def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
            sa, sb = float(np.std(a)), float(np.std(b))
            if sa < 1e-30 or sb < 1e-30:
                return 0.0
            return float(np.corrcoef(a, b)[0, 1])

        x_mid = 0.5 * (xi[0] + xi[-1])
        x_half = max(0.5 * (xi[-1] - xi[0]), 1e-15)
        deriv_corr = safe_corr(ri, dfi)
        gain_corr = safe_corr(ri, ((xi - x_mid) / x_half) * yi)

        r_smooth = gaussian_filter1d(ri, sigma=1.5)
        smooth_mad = max(1.4826 * np.median(np.abs(r_smooth - np.median(r_smooth))), 1e-15)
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
        x_span = max(x_max - x_min, 1e-15)
        x_mid = 0.5 * (x_min + x_max)
        x_half = 0.5 * x_span
        y_scale = max(float(np.std(y)), 1e-15)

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
            dx_init = float(np.clip(np.dot(ri, dfi) / (denom + 1e-30), -0.25 * x_span, 0.25 * x_span))
            proposals.append(
                DiscoveryEvent(
                    tag="x_offset",
                    kind="x_offset",
                    params=[ParamSpec("dx0", (-0.3 * x_span, 0.3 * x_span), init=dx_init, origin="x_offset")],
                )
            )

        if "gain_drift" not in existing_kinds:
            g_reg = ((xi - x_mid) / x_half) * state.y_pred[inlier]
            g_init = float(np.clip(np.dot(ri, g_reg) / (np.dot(g_reg, g_reg) + 1e-30), -0.8, 0.8))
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
            d1_init = float(np.dot(ri, xc) / (np.dot(xc, xc) + 1e-30))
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
            q2_init = float(np.dot(ri, xc2) / (np.dot(xc2, xc2) + 1e-30))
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
            w_lo = max(1e-12, w0 - dw)
            w_hi = max(w_lo + 1e-9, w0 + dw)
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
    # 5. 전체 발견 루프 (+ 단계별 스냅샷 기록)
    # ------------------------------------------------------------------
    def discover(
        self,
        x: np.ndarray,
        y: np.ndarray,
        base_expr: sp.Expr,
        base_params: list[ParamSpec],
        enable_sys_discovery: bool = True,
        enable_het_check: bool = True,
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
        x_half = max(0.5 * (x_max - x_min), 1e-15)
        log_sigma0 = float(np.log(self._estimate_noise_scale(x, y)))

        self.history.clear()
        self.stages.clear()
        if progress_callback is not None:
            progress_callback("Round 0: 초기 이론식 단독 피팅 (소자 파라미터 최적값 추정) 중...")

        init_state = self._fit_state(base_expr, [], base_params, x, y, log_sigma0)
        cur_state = init_state
        forward_records: list[tuple[DiscoveryEvent, FittedState]] = []
        log_step(
            f"[Round 0: Base] LogEvid={cur_state.log_evidence:.2f}, CV_ELPD={cur_state.cv_elpd:.2f}, "
            f"DW={cur_state.diag.durbin_watson:.2f}, Outliers={len(cur_state.diag.outlier_idx)}"
        )

        # 1단계: 전방 수식 역추적 (옵션 활성화 시)
        if enable_sys_discovery:
            for rd in range(1, self.max_rounds + 1):
                if progress_callback is not None:
                    progress_callback(f"Round {rd}/{self.max_rounds}: 숨겨진 외부 계통오차 후보 검증 중...")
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
                    if cand_state.corr_matrix.size > 0 and n_old < cand_state.corr_matrix.shape[0]:
                        C = np.abs(cand_state.corr_matrix.copy())
                        np.fill_diagonal(C, 0.0)
                        max_new_corr = float(np.max(C[n_old:, :]))
                    else:
                        max_new_corr = 0.0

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
                    log_step(f"[Round {rd}] 추가 계통오차 항 채택 없음 -> 구조 탐색 종료")
                    break

                ev_win, win_state, _ = best_cand
                log_step(
                    f"[Round {rd}: +{ev_win.tag}] dEvid=+{win_state.log_evidence - cur_state.log_evidence:.2f}, "
                    f"dELPD=+{win_state.cv_elpd - cur_state.cv_elpd:.2f}, "
                    f"d_eff={win_state.d_eff:.1f}/{len(win_state.param_specs)}, DW={win_state.diag.durbin_watson:.2f}"
                )
                cur_state = win_state
                forward_records.append((ev_win, win_state))
        else:
            log_step("[Option] 외부 계통오차 자동 탐색 비활성화 -> 이론식 단독 소자 오차 피팅만 수행")

        # 2단계: 후방 가지치기
        pruned = False
        if enable_sys_discovery and len(cur_state.events) > 1:
            if progress_callback is not None:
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
                        pruned = True
                        changed = True
                        break

        homo_final_state = cur_state

        # 단계별 스냅샷 리스트 조립
        self.stages.append(
            DiscoveryStage(
                step_idx=0,
                label="Stage 0: 초기 이론식 f₀(x)",
                added_tag=None,
                description=describe_event_tag(None),
                state=init_state,
            )
        )
        if not pruned:
            for idx, (ev, st_ev) in enumerate(forward_records, start=1):
                self.stages.append(
                    DiscoveryStage(
                        step_idx=idx,
                        label=f"Stage {idx}: +{ev.tag}",
                        added_tag=ev.tag,
                        description=describe_event_tag(ev.tag),
                        state=st_ev,
                    )
                )
        else:
            if progress_callback is not None:
                progress_callback("가지치기 반영된 순차 단계별 재피팅 구성 중...")
            prev_st = init_state
            n_ev = len(homo_final_state.events)
            for idx in range(1, n_ev + 1):
                ev_cur = homo_final_state.events[idx - 1]
                if idx == n_ev:
                    st_step = homo_final_state
                else:
                    sub_evs = homo_final_state.events[:idx]
                    sub_expr, sub_params = self._build_ast(
                        base_expr, base_params, sub_evs, x_mid, x_half, x_min
                    )
                    warm = np.concatenate(
                        [
                            prev_st.theta,
                            np.array(
                                [p.init if p.init is not None else 0.5 * sum(p.bounds) for p in ev_cur.params]
                            ),
                        ]
                    )
                    st_step = self._fit_state(
                        sub_expr, sub_evs, sub_params, x, y, log_sigma0, warm_theta=warm
                    )
                self.stages.append(
                    DiscoveryStage(
                        step_idx=idx,
                        label=f"Stage {idx}: +{ev_cur.tag}",
                        added_tag=ev_cur.tag,
                        description=describe_event_tag(ev_cur.tag),
                        state=st_step,
                    )
                )
                prev_st = st_step

        # 3단계: 이분산 계통오차 분리
        if enable_het_check:
            if progress_callback is not None:
                progress_callback("이분산(Heteroscedastic) 노이즈 구조 검증 중...")
            x_tilde = (x - x_mid) / x_half
            y_tilde = np.abs(cur_state.y_pred) / max(float(np.std(y)), 1e-15)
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
                self.stages.append(
                    DiscoveryStage(
                        step_idx=len(self.stages),
                        label=f"Stage {len(self.stages)}: +이분산 σ(x)",
                        added_tag="heteroscedastic",
                        description=describe_event_tag("heteroscedastic"),
                        state=cur_state,
                    )
                )
            else:
                log_step(f"[Variance Check] 동분산(Homoscedastic) 유지 (dEvid={d_evid_het:+.2f})")

        return init_state, cur_state

    # ------------------------------------------------------------------
    # 6. 텍스트 리포트 생성 (소자 스펙 비교 포함)
    # ------------------------------------------------------------------
    def format_report(
        self,
        x: np.ndarray,
        y: np.ndarray,
        init_state: FittedState,
        final_state: FittedState,
        comp_analysis: dict | None = None,
    ) -> str:
        lines: list[str] = []
        lines.append("=" * 92)
        lines.append("1. 탐색 히스토리 (Base Fit -> Forward Discovery -> Pruning -> Heteroscedastic Check)")
        lines.append("=" * 92)
        for line in self.history:
            lines.append("  " + line)

        if comp_analysis is not None:
            lines.append("\n" + "=" * 92)
            lines.append("2. 소자 스펙 대비 오차 분석 (Component Spec vs Optimal Fit)")
            lines.append("=" * 92)
            for row in comp_analysis["rows"]:
                lines.append(
                    f"  {row['소자']:<10} [{row['구분']:<4}] | 스펙={row['스펙값']:>12} (허용 {row['허용오차(%)']:>6}) | "
                    f"최종={row['최종 최적값']:>12} ± {row['불확실성 (±1σ)']:<10} | "
                    f"오차={row['상대 오차 (%)']:>9} | |z|={row['유의성 (|z|)']:>6} | 판정: {row['판정']}"
                )
            if comp_analysis["identifiability_warnings"]:
                lines.append("  [식별성/다중공선성 경고]")
                for w in comp_analysis["identifiability_warnings"]:
                    lines.append("   ! " + w)
            if comp_analysis["has_full_spec"]:
                s = comp_analysis["summary"]
                lines.append("  [오차 원인 3분할 (인라이어 기준)]")
                lines.append(f"   * 스펙 이론식 대비 총 RMSE        : {fmt_num(s['rmse_spec'])}")
                lines.append(f"   * 순수 소자 오차 신호 RMS (Δy_comp): {fmt_num(s['rms_comp'])}")
                lines.append(f"   * 외부 계통오차 신호 RMS (Δy_sys) : {fmt_num(s['rms_sys'])}")
                lines.append(f"   * 최종 잔여 확률 노이즈 RMSE      : {fmt_num(s['rmse_final'])}")

        lines.append("\n" + "=" * 92)
        lines.append("3. 역추적된 완전 수식 (Symbolic Reconstruction)")
        lines.append("=" * 92)
        lines.append(f"  초기 가정식 f0(x) : {init_state.expr}")
        lines.append(f"  완전 역추적 f(x)  : {final_state.expr}")
        sub_map = {
            sp.Symbol(p.name, real=True): sp.Float(val, 5)
            for p, val in zip(final_state.param_specs, final_state.theta)
        }
        lines.append(f"  수치 대입식 f(x)  : {final_state.expr.subs(sub_map)}")

        lines.append("\n" + "=" * 92)
        lines.append("4. 전체 파라미터 편향 복원 및 공선성 (De-biasing & Identifiability)")
        lines.append("=" * 92)
        n_base = len(init_state.param_specs)
        lines.append(
            f"  {'Param':<10} | {'Origin':<14} | {'Initial(Biased)':>15} | {'Final(Debiased)':>24} | {'VIF':>6}"
        )
        lines.append("  " + "-" * 82)
        for i, p in enumerate(final_state.param_specs):
            init_str = fmt_num(init_state.theta[i], sig=5, signed=True) if i < n_base else "(hidden)"
            fin_str = f"{fmt_num(final_state.theta[i], sig=5, signed=True)} +/- {fmt_num(final_state.theta_std[i], sig=3)}"
            lines.append(f"  {p.name:<10} | {p.origin:<14} | {init_str:>15} | {fin_str:>24} | {final_state.vif[i]:6.2f}")

        lines.append("\n" + "=" * 92)
        lines.append("5. 계통오차 및 분산 분해 리포트 (Systematic Error Budget)")
        lines.append("=" * 92)
        inlier = np.ones(x.size, dtype=bool)
        inlier[final_state.diag.outlier_idx] = False
        yi = y[inlier]
        var_tot = max(float(np.var(yi)), 1e-30)
        mse_init = float(np.mean((yi - init_state.y_pred[inlier]) ** 2))
        mse_final = float(np.mean((yi - final_state.y_pred[inlier]) ** 2))
        sys_explained = max(0.0, mse_init - mse_final)

        lines.append(f"  * 인라이어 전체 분산          : {fmt_num(var_tot)} (100.0%)")
        lines.append(
            f"  * 초기 이론식 설명 분산       : {fmt_num(max(0.0, var_tot - mse_init))} "
            f"({100.0 * max(0.0, var_tot - mse_init) / var_tot:.2f}%)"
        )
        lines.append(
            f"  * 숨겨진 계통 물리항 설명분산 : {fmt_num(sys_explained)} ({100.0 * sys_explained / var_tot:.2f}%)"
        )
        lines.append(
            f"  * 잔여 순수 확률 노이즈 MSE   : {fmt_num(mse_final)} ({100.0 * mse_final / var_tot:.2f}%)"
        )
        lines.append(
            f"  * 잔차 최종 진단              : DW={final_state.diag.durbin_watson:.2f}, "
            f"Lag1={final_state.diag.lag1_autocorr:+.2f}, Lomb p={final_state.diag.lomb_f_pvalue:.3f}"
        )
        if final_state.heteroscedastic:
            s0 = np.exp(final_state.noise_params[0])
            ex, ey = final_state.noise_params[1], final_state.noise_params[2]
            lines.append(
                f"  * 이분산 노이즈 구조          : sigma(x) = {fmt_num(s0)} * exp({ex:+.3f}*x_tilde {ey:+.3f}*|y_tilde|)"
            )
        else:
            lines.append(f"  * 동분산 노이즈 크기          : sigma = {fmt_num(float(np.exp(final_state.noise_params[0])))}")

        lines.append(f"  * 탐지된 이상치/글리치 ({len(final_state.diag.outlier_idx)}개):")
        for idx in final_state.diag.outlier_idx:
            res_i = y[idx] - final_state.y_pred[idx]
            lines.append(
                f"      idx={idx:3d}, x={fmt_num(x[idx])}, resid={fmt_num(res_i, signed=True)}, "
                f"Student-t 가중치={final_state.weights[idx]:.4f} (자동 억제됨)"
            )
        return "\n".join(lines)


# ======================================================================
# Component Error Analysis Engine
# ======================================================================
def analyze_component_errors(
    x: np.ndarray,
    y: np.ndarray,
    raw_base_expr: sp.Expr,
    comp_specs: list[ComponentSpec],
    init_state: FittedState,
    final_state: FittedState,
) -> dict:
    """최적 피팅 파라미터와 실제 소자 스펙(Nominal, Tolerance) 비교 및 오차 원인 분해"""
    inlier_mask = np.ones(x.size, dtype=bool)
    inlier_mask[final_state.diag.outlier_idx] = False
    x_in = x[inlier_mask]
    y_in = y[inlier_mask]

    free_names = [p.name for p in init_state.param_specs]
    init_free_map = {name: float(init_state.theta[i]) for i, name in enumerate(free_names)}
    fin_free_map = {name: float(final_state.theta[i]) for i, name in enumerate(free_names)}
    fin_std_map = {name: float(final_state.theta_std[i]) for i, name in enumerate(free_names)}
    fin_vif_map = {name: float(final_state.vif[i]) for i, name in enumerate(free_names)}

    # 전체 소자 값 맵 (고정 소자 포함)
    debiased_base_map: dict[str, float] = {}
    spec_map: dict[str, float] = {}
    has_full_spec = True
    for cs in comp_specs:
        if cs.fixed:
            if cs.nominal is None:
                has_full_spec = False
            else:
                debiased_base_map[cs.name] = float(cs.nominal)
                spec_map[cs.name] = float(cs.nominal)
        else:
            debiased_base_map[cs.name] = fin_free_map[cs.name]
            if cs.nominal is not None:
                spec_map[cs.name] = float(cs.nominal)
            else:
                has_full_spec = False

    y_debiased_base = eval_symbolic_expr(raw_base_expr, x, debiased_base_map)
    y_spec = eval_symbolic_expr(raw_base_expr, x, spec_map) if has_full_spec else None

    # 식별성·다중공선성 진단 (기본 소자 간)
    ident_warnings: list[str] = []
    n_free_base = len(free_names)
    max_corr_map: dict[str, float] = {n: 0.0 for n in free_names}
    if n_free_base > 0 and final_state.corr_matrix.size > 0:
        C_all = np.abs(final_state.corr_matrix.copy())
        np.fill_diagonal(C_all, 0.0)
        for i, name in enumerate(free_names):
            max_corr_map[name] = float(np.max(C_all[i, :]))
        for i in range(n_free_base):
            for j in range(i + 1, n_free_base):
                c_ij = float(final_state.corr_matrix[i, j])
                if abs(c_ij) >= 0.95:
                    ident_warnings.append(
                        f"`{free_names[i]}`와 `{free_names[j]}`의 사후 상관계수가 {c_ij:+.3f}로 매우 높습니다. "
                        "수식 구조상 두 소자가 결합(예: R·C 곱)되어 개별 오차를 독립적으로 분리하기 어렵습니다. "
                        "한 소자를 측정값으로 고정(Fixed)하거나 결합 파라미터로 해석하세요."
                    )
        if init_state.d_eff < 0.75 * n_free_base:
            ident_warnings.append(
                f"초기 이론식의 유효 자유도(d_eff={init_state.d_eff:.2f}/{n_free_base})가 자유 소자 수보다 작습니다. "
                "일부 소자는 현재 데이터만으로 식별이 불충분합니다."
            )

    rows: list[dict] = []
    plot_items: list[dict] = []

    for cs in comp_specs:
        unit_suffix = f" ({cs.unit})" if cs.unit else ""
        label_name = f"{cs.name}{unit_suffix}"

        if cs.fixed:
            rows.append(
                {
                    "소자": label_name,
                    "구분": "고정",
                    "스펙값": fmt_num(cs.nominal),
                    "허용오차(%)": f"±{cs.tol_pct:.3g}%" if cs.tol_pct is not None else "-",
                    "초기 피팅값": fmt_num(cs.nominal),
                    "초기 오차 (%)": "0.00%",
                    "최종 최적값": fmt_num(cs.nominal),
                    "불확실성 (±1σ)": "0 (고정)",
                    "절대 오차 (Δ)": "0",
                    "상대 오차 (%)": "0.00%",
                    "유의성 (|z|)": "-",
                    "VIF": "-",
                    "단독 RMS 기여": "0",
                    "판정": "⚪ 고정값 (Fixed)",
                }
            )
            continue

        th_init = init_free_map[cs.name]
        th_fin = fin_free_map[cs.name]
        th_std = fin_std_map[cs.name]
        vif_v = fin_vif_map[cs.name]
        max_c = max_corr_map[cs.name]

        abs_err: float | None = None
        rel_err_fin: float | None = None
        rel_err_init: float | None = None
        rel_std: float | None = None
        z_score: float | None = None
        rms_impact: float | None = None

        if cs.nominal is not None:
            abs_err = th_fin - cs.nominal
            if abs(cs.nominal) > 1e-30:
                rel_err_fin = 100.0 * abs_err / cs.nominal
                rel_err_init = 100.0 * (th_init - cs.nominal) / cs.nominal
                rel_std = 100.0 * th_std / abs(cs.nominal)
            z_score = abs(abs_err) / max(th_std, 1e-30)

            # 해당 소자만 스펙값으로 되돌렸을 때의 정확한 반사실적 출력 RMS 변화량
            cf_map = dict(debiased_base_map)
            cf_map[cs.name] = float(cs.nominal)
            y_cf = eval_symbolic_expr(raw_base_expr, x_in, cf_map)
            y_db_in = y_debiased_base[inlier_mask]
            if np.all(np.isfinite(y_cf)) and np.all(np.isfinite(y_db_in)):
                rms_impact = float(np.sqrt(np.mean((y_db_in - y_cf) ** 2)))

        # 스펙 판정 로직
        if cs.nominal is None:
            verdict = "➖ 스펙 미입력"
        elif vif_v > 25.0 or max_c > 0.97:
            verdict = "⚠️ 식별 불가 (공선성 과다)"
        elif cs.tol_pct is not None and rel_err_fin is not None and rel_std is not None:
            tol_p = float(cs.tol_pct)
            ci95_lo = abs(rel_err_fin) - 1.96 * rel_std
            ci95_hi = abs(rel_err_fin) + 1.96 * rel_std
            if abs(rel_err_fin) > tol_p and (z_score is not None and z_score >= 2.0):
                verdict = "🔴 스펙 이탈 (오차 유의)"
            elif abs(rel_err_fin) > tol_p or ci95_hi > tol_p:
                verdict = "🟠 경계 / 불확실성 걸침"
            elif ci95_lo <= tol_p:
                verdict = "🟢 스펙 정상 (In-Spec)"
            else:
                verdict = "🟠 경계 / 불확실성 걸침"
        else:
            if z_score is not None and z_score >= 2.0:
                verdict = "🟡 유의한 편차 (허용오차 미지정)"
            else:
                verdict = "🟢 스펙과 유의차 없음"

        rows.append(
            {
                "소자": label_name,
                "구분": "피팅",
                "스펙값": fmt_num(cs.nominal),
                "허용오차(%)": f"±{cs.tol_pct:.3g}%" if cs.tol_pct is not None else "-",
                "초기 피팅값": fmt_num(th_init),
                "초기 오차 (%)": f"{rel_err_init:+.2f}%" if rel_err_init is not None else "-",
                "최종 최적값": fmt_num(th_fin),
                "불확실성 (±1σ)": fmt_num(th_std, sig=3),
                "절대 오차 (Δ)": fmt_num(abs_err, signed=True),
                "상대 오차 (%)": f"{rel_err_fin:+.2f}%" if rel_err_fin is not None else "-",
                "유의성 (|z|)": f"{z_score:.2f}" if z_score is not None else "-",
                "VIF": f"{vif_v:.2f}",
                "단독 RMS 기여": fmt_num(rms_impact, sig=4),
                "판정": verdict,
            }
        )

        if rel_err_fin is not None:
            plot_items.append(
                {
                    "name": label_name,
                    "rel_err_init": rel_err_init,
                    "rel_err_fin": rel_err_fin,
                    "rel_ci95": 1.96 * rel_std if rel_std is not None else 0.0,
                    "tol_pct": cs.tol_pct,
                    "rms_impact": rms_impact if rms_impact is not None else 0.0,
                    "verdict": verdict,
                }
            )

    summary = {}
    if has_full_spec and y_spec is not None:
        r_spec = y_in - y_spec[inlier_mask]
        dy_comp = y_debiased_base[inlier_mask] - y_spec[inlier_mask]
        dy_sys = final_state.y_pred[inlier_mask] - y_debiased_base[inlier_mask]
        r_fin = y_in - final_state.y_pred[inlier_mask]
        summary = {
            "rmse_spec": float(np.sqrt(np.mean(r_spec**2))),
            "rms_comp": float(np.sqrt(np.mean(dy_comp**2))),
            "rms_sys": float(np.sqrt(np.mean(dy_sys**2))),
            "rmse_final": float(np.sqrt(np.mean(r_fin**2))),
            "rmse_init": float(np.sqrt(np.mean((y_in - init_state.y_pred[inlier_mask]) ** 2))),
        }

    return {
        "rows": rows,
        "plot_items": plot_items,
        "identifiability_warnings": ident_warnings,
        "has_full_spec": has_full_spec,
        "y_spec": y_spec,
        "y_debiased_base": y_debiased_base,
        "summary": summary,
    }


# ======================================================================
# GUI & Visualization Helper Functions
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
    **{k: sp.Symbol(k, real=True) for k in ("N", "S", "C", "Q", "O", "I", "E", "beta", "gamma")},
}

PRESET_SPECS = {
    "RLC": {
        "expr": "V0 / sqrt(R**2 + (2*pi*x*L - 1/(2*pi*x*C))**2)",
        "specs": {
            "V0": {"nominal": "5.0", "tol_pct": "1", "unit": "V", "lower": "", "upper": "", "fixed": True},
            "R": {"nominal": "50", "tol_pct": "5", "unit": "Ω", "lower": "", "upper": "", "fixed": False},
            "L": {"nominal": "10m", "tol_pct": "5", "unit": "H", "lower": "", "upper": "", "fixed": False},
            "C": {"nominal": "1u", "tol_pct": "10", "unit": "F", "lower": "", "upper": "", "fixed": False},
        },
    },
    "DAMPED": {
        "expr": "A * exp(-k * x) * cos(w * x) + c",
        "specs": {
            "A": {"nominal": "3.0", "tol_pct": "5", "unit": "", "lower": "0.2", "upper": "8.0", "fixed": False},
            "k": {"nominal": "0.35", "tol_pct": "5", "unit": "1/s", "lower": "0.02", "upper": "2.0", "fixed": False},
            "w": {"nominal": "2.5", "tol_pct": "2", "unit": "rad/s", "lower": "0.5", "upper": "5.0", "fixed": False},
            "c": {"nominal": "1.0", "tol_pct": "5", "unit": "", "lower": "-3.0", "upper": "4.0", "fixed": False},
        },
    },
}


def generate_rlc_demo_data(seed: int = 2026) -> pd.DataFrame:
    """직렬 RLC 공진 전류 실험 데모: 소자 오차(R +9%, L +2%, C -13%) + 외부 오프셋/드리프트 + 글리치"""
    rng = np.random.default_rng(seed)
    freq = np.linspace(500.0, 3200.0, 140)
    x_mid, x_half = 0.5 * (freq[0] + freq[-1]), 0.5 * (freq[-1] - freq[0])

    # 실제 소자값 (스펙: V0=5V, R=50Ω±5%, L=10mH±5%, C=1uF±10%)
    V0_true = 5.0
    R_true = 54.5      # +9.0% (스펙 이탈!)
    L_true = 10.2e-3   # +2.0% (정상)
    C_true = 0.87e-6   # -13.0% (스펙 이탈!)

    omega = 2.0 * np.pi * freq
    I_true = V0_true / np.sqrt(R_true**2 + (omega * L_true - 1.0 / (omega * C_true)) ** 2)

    # 외부 계통오차 (전류계 영점 오프셋 + 프로브 선형 드리프트)
    I_sys = 0.0045 + 0.0035 * (freq - x_mid) / x_half
    I_obs = I_true + I_sys + rng.normal(0.0, 0.0010, size=freq.size)

    # 측정 글리치 3개
    glitch_idx = [22, 68, 115]
    I_obs[glitch_idx] += np.array([0.028, -0.032, 0.025])
    return pd.DataFrame({"freq_Hz": freq, "current_A": I_obs})


def generate_damped_demo_data(seed: int = 2026) -> pd.DataFrame:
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
    cleaned = expr_str.replace("^", "**")
    expr = sp.sympify(cleaned, locals=SAFE_SYMPY_LOCALS)
    free_syms = sorted(expr.free_symbols, key=lambda s: s.name)
    repl = {s: sp.Symbol(s.name, real=True) for s in free_syms}
    expr = expr.subs(repl)
    names = [s.name for s in free_syms]
    if "x" not in names:
        raise ValueError("수식에 독립변수 `x`가 반드시 포함되어야 합니다.")
    param_names = [n for n in names if n != "x"]
    if not param_names:
        raise ValueError("피팅할 소자(파라미터)가 최소 1개 이상 필요합니다.")
    return expr, param_names


def _prepare_residual_display(
    x: np.ndarray,
    y: np.ndarray,
    state: FittedState,
    standardized: bool = False,
    zoom_inliers: bool = True,
    ref_outlier_idx: np.ndarray | None = None,
) -> dict:
    order = np.argsort(x)
    xs = x[order]
    ys = y[order]
    y_pred = state.y_pred[order]
    sig = np.maximum(state.sigma_vec[order], 1e-30)
    r_raw = ys - y_pred

    if standardized:
        r_disp = r_raw / sig
        band_disp = np.full_like(r_disp, 2.0)
        y_label = "표준화 잔차 (r / σ)"
    else:
        r_disp = r_raw
        band_disp = 2.0 * sig
        y_label = "잔차 (y - f)"

    out_idx = state.diag.outlier_idx if ref_outlier_idx is None else ref_outlier_idx
    outlier_mask = np.zeros(x.size, dtype=bool)
    outlier_mask[out_idx] = True
    out_s = outlier_mask[order]
    in_s = ~out_s

    r_in = r_disp[in_s] if np.any(in_s) else r_disp
    band_in = band_disp[in_s] if np.any(in_s) else band_disp

    if np.sum(in_s) >= 7:
        smooth_sigma = float(np.clip(np.sum(in_s) / 45.0, 1.2, 3.0))
        r_smooth = gaussian_filter1d(r_disp[in_s], sigma=smooth_sigma)
    else:
        r_smooth = None

    if zoom_inliers:
        max_in = float(np.max(np.abs(r_in))) if r_in.size else 1.0
        max_band = float(np.max(band_in)) if band_in.size else 1.0
        y_lim = max(1.25 * max_in, 1.15 * max_band, 1e-15)
    else:
        max_all = float(np.max(np.abs(r_disp))) if r_disp.size else 1.0
        max_band = float(np.max(band_disp)) if band_disp.size else 1.0
        y_lim = max(1.15 * max_all, 1.15 * max_band, 1e-15)

    rmse_in = (
        float(np.sqrt(np.mean((ys[in_s] - y_pred[in_s]) ** 2)))
        if np.any(in_s)
        else float(np.sqrt(np.mean(r_raw**2)))
    )

    return {
        "order": order,
        "xs": xs,
        "ys": ys,
        "y_pred": y_pred,
        "sig": sig,
        "r_raw": r_raw,
        "r_disp": r_disp,
        "band_disp": band_disp,
        "out_s": out_s,
        "in_s": in_s,
        "r_smooth": r_smooth,
        "y_lim": y_lim,
        "y_range": [-y_lim, y_lim],
        "y_label": y_label,
        "rmse_in": rmse_in,
    }


def _add_fit_traces(
    fig: go.Figure,
    row: int,
    col: int,
    disp: dict,
    fit_name: str,
    prev_y_pred_sorted: np.ndarray | None = None,
    show_legend: bool = False,
    fit_color: str = "#1f77b4",
) -> None:
    xs = disp["xs"]
    ys = disp["ys"]
    y_pred = disp["y_pred"]
    sig = disp["sig"]
    in_s = disp["in_s"]
    out_s = disp["out_s"]

    fig.add_trace(
        go.Scatter(
            x=np.concatenate([xs, xs[::-1]]),
            y=np.concatenate([y_pred + 2.0 * sig, (y_pred - 2.0 * sig)[::-1]]),
            fill="toself",
            fillcolor="rgba(31, 119, 180, 0.14)",
            line=dict(color="rgba(255,255,255,0)"),
            name="±2σ 밴드",
            legendgroup="fit_band",
            showlegend=show_legend,
            hoverinfo="skip",
        ),
        row=row,
        col=col,
    )
    fig.add_trace(
        go.Scatter(
            x=xs[in_s],
            y=ys[in_s],
            mode="markers",
            name="관측값 (Inliers)",
            legendgroup="obs_in",
            showlegend=show_legend,
            marker=dict(size=5, color="#2c3e50", opacity=0.72),
            hovertemplate="x=%{x:.4g}<br>y=%{y:.5g}<extra></extra>",
        ),
        row=row,
        col=col,
    )
    if np.any(out_s):
        fig.add_trace(
            go.Scatter(
                x=xs[out_s],
                y=ys[out_s],
                mode="markers",
                name="이상치 (Glitch)",
                legendgroup="obs_out",
                showlegend=show_legend,
                marker=dict(size=8.5, color="#e74c3c", symbol="x", line=dict(width=1.8)),
                hovertemplate="x=%{x:.4g}<br>이상치 y=%{y:.5g}<extra></extra>",
            ),
            row=row,
            col=col,
        )
    if prev_y_pred_sorted is not None:
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=prev_y_pred_sorted,
                mode="lines",
                name="직전 단계 피팅",
                legendgroup="prev_fit",
                showlegend=show_legend,
                line=dict(color="#95a5a6", width=1.8, dash="dash"),
                hovertemplate="x=%{x:.4g}<br>직전 f=%{y:.5g}<extra></extra>",
            ),
            row=row,
            col=col,
        )
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=y_pred,
            mode="lines",
            name=fit_name,
            legendgroup="cur_fit",
            showlegend=show_legend,
            line=dict(color=fit_color, width=2.5),
            hovertemplate="x=%{x:.4g}<br>현재 f=%{y:.5g}<extra></extra>",
        ),
        row=row,
        col=col,
    )


def _add_residual_traces(
    fig: go.Figure,
    row: int,
    col: int,
    disp: dict,
    zoom_inliers: bool,
    show_smooth: bool,
    show_legend: bool = False,
    point_color: str = "#1f77b4",
    band_rgba: str = "rgba(31, 119, 180, 0.14)",
    y_lim_override: float | None = None,
) -> None:
    xs = disp["xs"]
    in_s = disp["in_s"]
    out_s = disp["out_s"]
    r_disp = disp["r_disp"]
    band = disp["band_disp"]
    y_lim = disp["y_lim"] if y_lim_override is None else y_lim_override

    fig.add_trace(
        go.Scatter(
            x=np.concatenate([xs, xs[::-1]]),
            y=np.concatenate([band, (-band)[::-1]]),
            fill="toself",
            fillcolor=band_rgba,
            line=dict(color="rgba(255,255,255,0)"),
            name="±2σ 노이즈 밴드",
            legendgroup="res_band",
            showlegend=show_legend,
            hoverinfo="skip",
        ),
        row=row,
        col=col,
    )
    fig.add_hline(y=0.0, line_dash="dot", line_color="#7f8c8d", line_width=1.2, row=row, col=col)
    fig.add_trace(
        go.Scatter(
            x=xs[in_s],
            y=r_disp[in_s],
            mode="markers",
            name="인라이어 잔차",
            legendgroup="res_in",
            showlegend=show_legend,
            marker=dict(size=5.5, color=point_color, opacity=0.82),
            hovertemplate="x=%{x:.4g}<br>잔차=%{y:+.4g}<extra></extra>",
        ),
        row=row,
        col=col,
    )
    if show_smooth and disp["r_smooth"] is not None:
        fig.add_trace(
            go.Scatter(
                x=xs[in_s],
                y=disp["r_smooth"],
                mode="lines",
                name="잔차 평활 추세선",
                legendgroup="res_smooth",
                showlegend=show_legend,
                line=dict(color="#e67e22", width=2.2),
                hovertemplate="x=%{x:.4g}<br>평활 추세=%{y:+.4g}<extra></extra>",
            ),
            row=row,
            col=col,
        )
    if np.any(out_s):
        x_out = xs[out_s]
        r_out = r_disp[out_s]
        if zoom_inliers:
            inside = np.abs(r_out) <= y_lim
            above = r_out > y_lim
            below = r_out < -y_lim
            if np.any(inside):
                fig.add_trace(
                    go.Scatter(
                        x=x_out[inside],
                        y=r_out[inside],
                        mode="markers",
                        name="이상치 잔차",
                        legendgroup="res_out",
                        showlegend=show_legend,
                        marker=dict(size=8, color="#e74c3c", symbol="x", line=dict(width=1.8)),
                        hovertemplate="x=%{x:.4g}<br>이상치 잔차=%{y:+.4g}<extra></extra>",
                    ),
                    row=row,
                    col=col,
                )
            if np.any(above):
                fig.add_trace(
                    go.Scatter(
                        x=x_out[above],
                        y=np.full(np.sum(above), 0.92 * y_lim),
                        customdata=r_out[above],
                        mode="markers",
                        name="범위 초과 이상치 (▲/▼)",
                        legendgroup="res_clip",
                        showlegend=show_legend,
                        marker=dict(size=9, color="#e74c3c", symbol="triangle-up", line=dict(width=1, color="#ffffff")),
                        hovertemplate="x=%{x:.4g}<br>실제 잔차=%{customdata:+.4g} (상단 클리핑)<extra></extra>",
                    ),
                    row=row,
                    col=col,
                )
            if np.any(below):
                fig.add_trace(
                    go.Scatter(
                        x=x_out[below],
                        y=np.full(np.sum(below), -0.92 * y_lim),
                        customdata=r_out[below],
                        mode="markers",
                        name="범위 초과 이상치 (▲/▼)",
                        legendgroup="res_clip",
                        showlegend=False,
                        marker=dict(size=9, color="#e74c3c", symbol="triangle-down", line=dict(width=1, color="#ffffff")),
                        hovertemplate="x=%{x:.4g}<br>실제 잔차=%{customdata:+.4g} (하단 클리핑)<extra></extra>",
                    ),
                    row=row,
                    col=col,
                )
        else:
            fig.add_trace(
                go.Scatter(
                    x=x_out,
                    y=r_out,
                    mode="markers",
                    name="이상치 잔차",
                    legendgroup="res_out",
                    showlegend=show_legend,
                    marker=dict(size=8, color="#e74c3c", symbol="x", line=dict(width=1.8)),
                    hovertemplate="x=%{x:.4g}<br>이상치 잔차=%{y:+.4g}<extra></extra>",
                ),
                row=row,
                col=col,
            )

    fig.update_yaxes(range=[-y_lim, y_lim], title_text=disp["y_label"], row=row, col=col)


def build_spec_decomposition_fig(
    x: np.ndarray,
    y: np.ndarray,
    final_state: FittedState,
    comp_analysis: dict,
) -> go.Figure:
    """스펙 이론곡선 vs 편향복원 소자곡선 vs 최종곡선 + 오차 원인(소자 vs 외부계통) 분해"""
    order = np.argsort(x)
    xs = x[order]
    ys = y[order]
    y_spec = comp_analysis["y_spec"][order]
    y_db = comp_analysis["y_debiased_base"][order]
    y_fin = final_state.y_pred[order]

    out_mask = np.zeros(x.size, dtype=bool)
    out_mask[final_state.diag.outlier_idx] = True
    out_s = out_mask[order]
    in_s = ~out_s

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.09,
        row_heights=[0.54, 0.46],
        subplot_titles=(
            "① 스펙 이론곡선 f₀(x; θ_spec) vs 편향복원 소자곡선 f₀(x; θ_final) vs 최종 역추적 f(x)",
            "② 스펙 대비 총 오차 (y - y_spec) 분해: 순수 소자 오차(Δy_comp) vs 외부 계통오차(Δy_sys)",
        ),
    )

    # Top panel
    fig.add_trace(
        go.Scatter(
            x=xs[in_s],
            y=ys[in_s],
            mode="markers",
            name="측정 데이터 (Inliers)",
            marker=dict(size=5.5, color="#2c3e50", opacity=0.72),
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
                name="이상치 (Glitch)",
                marker=dict(size=8.5, color="#e74c3c", symbol="x", line=dict(width=1.8)),
            ),
            row=1,
            col=1,
        )
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=y_spec,
            mode="lines",
            name="데이터시트 스펙 이론곡선",
            line=dict(color="#27ae60", width=2.3, dash="dash"),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=y_db,
            mode="lines",
            name="소자 오차만 반영한 이론곡선",
            line=dict(color="#e67e22", width=2.2, dash="dot"),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=y_fin,
            mode="lines",
            name="최종 모델 (소자 + 외부계통)",
            line=dict(color="#1f77b4", width=2.6),
        ),
        row=1,
        col=1,
    )

    # Bottom panel: Error decomposition relative to nominal spec
    r_spec_in = ys[in_s] - y_spec[in_s]
    dy_comp = y_db - y_spec
    dy_sys = y_fin - y_db

    fig.add_hline(y=0.0, line_dash="dot", line_color="#7f8c8d", line_width=1.2, row=2, col=1)
    fig.add_trace(
        go.Scatter(
            x=xs[in_s],
            y=r_spec_in,
            mode="markers",
            name="총 스펙 대비 편차 (y - y_spec)",
            marker=dict(size=5, color="#7f8c8d", opacity=0.65),
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=dy_comp,
            mode="lines",
            name="순수 소자 오차 기여 (Δy_comp)",
            line=dict(color="#e67e22", width=2.6),
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=dy_sys,
            mode="lines",
            name="외부 계통오차 기여 (Δy_sys)",
            line=dict(color="#8e44ad", width=2.4, dash="dash"),
        ),
        row=2,
        col=1,
    )

    fig.update_yaxes(title_text="y", row=1, col=1)
    fig.update_yaxes(title_text="스펙 대비 편차 (Δy)", row=2, col=1)
    fig.update_xaxes(title_text="x", row=2, col=1)
    fig.update_layout(
        height=700,
        margin=dict(l=20, r=20, t=70, b=25),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        hovermode="x unified",
    )
    return fig


def build_component_error_chart(plot_items: list[dict]) -> go.Figure:
    """소자별 상대 오차(%) 및 95% 신뢰구간 vs 허용오차 밴드 비교 차트"""
    names = [it["name"] for it in plot_items]
    init_err = [it["rel_err_init"] for it in plot_items]
    fin_err = [it["rel_err_fin"] for it in plot_items]
    fin_ci = [it["rel_ci95"] for it in plot_items]

    fig = go.Figure()

    # 각 소자별 허용오차(±%) 밴드 표시
    for i, it in enumerate(plot_items):
        if it["tol_pct"] is not None:
            tol = float(it["tol_pct"])
            fig.add_shape(
                type="rect",
                x0=-tol,
                x1=tol,
                y0=i - 0.34,
                y1=i + 0.34,
                fillcolor="rgba(46, 204, 113, 0.22)",
                line=dict(color="rgba(39, 174, 96, 0.7)", width=1.2, dash="dot"),
                layer="below",
            )

    fig.add_vline(x=0.0, line_dash="solid", line_color="#7f8c8d", line_width=1.2)

    fig.add_trace(
        go.Scatter(
            x=init_err,
            y=list(range(len(names))),
            mode="markers",
            name="초기 단순 피팅 오차 (계통오차 보정 전)",
            marker=dict(size=10, color="#95a5a6", symbol="diamond-open", line=dict(width=2)),
            hovertemplate="%{text}<br>초기 오차=%{x:+.2f}%<extra></extra>",
            text=names,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fin_err,
            y=list(range(len(names))),
            error_x=dict(type="data", array=fin_ci, visible=True, thickness=2.0, width=6),
            mode="markers",
            name="최종 편향 복원 오차 (±95% CI)",
            marker=dict(
                size=12,
                color=[
                    "#e74c3c" if "이탈" in it["verdict"]
                    else "#f39c12" if ("경계" in it["verdict"] or "식별" in it["verdict"])
                    else "#2980b9"
                    for it in plot_items
                ],
                symbol="circle",
            ),
            hovertemplate="%{text}<br>최종 오차=%{x:+.2f}%<extra></extra>",
            text=names,
        )
    )

    fig.update_yaxes(
        tickmode="array",
        tickvals=list(range(len(names))),
        ticktext=names,
        autorange="reversed",
    )
    fig.update_xaxes(title_text="스펙 대비 상대 오차 (%) — 초록 음영이 소자 허용오차 범위")
    fig.update_layout(
        title="소자별 스펙 대비 상대 오차(%) 및 계통오차 보정 전·후 비교",
        height=max(300, 95 * len(names) + 120),
        margin=dict(l=20, r=20, t=65, b=35),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


def build_all_stages_grid_fig(
    x: np.ndarray,
    y: np.ndarray,
    stages: list[DiscoveryStage],
    ref_outlier_idx: np.ndarray,
    standardized: bool = False,
    zoom_inliers: bool = True,
    show_smooth: bool = True,
    share_res_scale: bool = False,
) -> go.Figure:
    n_stages = len(stages)
    disps = [
        _prepare_residual_display(
            x, y, stg.state, standardized=standardized, zoom_inliers=zoom_inliers, ref_outlier_idx=ref_outlier_idx
        )
        for stg in stages
    ]
    global_res_lim = max(d["y_lim"] for d in disps) if share_res_scale else None

    titles: list[str] = []
    for stg, d in zip(stages, disps):
        titles.append(f"{stg.label} — 피팅 ({stg.description})")
        titles.append(
            f"잔차 | RMSE={fmt_num(d['rmse_in'], sig=4)}, DW={stg.state.diag.durbin_watson:.2f}, "
            f"Lag1={stg.state.diag.lag1_autocorr:+.2f}, Lomb p={stg.state.diag.lomb_f_pvalue:.3f}"
        )

    v_space = min(0.08, 0.45 / max(n_stages - 1, 1)) if n_stages > 1 else 0.08
    fig = make_subplots(
        rows=n_stages,
        cols=2,
        shared_xaxes=True,
        horizontal_spacing=0.07,
        vertical_spacing=v_space,
        column_widths=[0.48, 0.52],
        subplot_titles=titles,
    )

    for idx, (stg, d) in enumerate(zip(stages, disps)):
        row = idx + 1
        prev_pred = disps[idx - 1]["y_pred"] if idx > 0 else None
        _add_fit_traces(
            fig,
            row=row,
            col=1,
            disp=d,
            fit_name="현재 단계 피팅",
            prev_y_pred_sorted=prev_pred,
            show_legend=(idx == 0),
        )
        _add_residual_traces(
            fig,
            row=row,
            col=2,
            disp=d,
            zoom_inliers=zoom_inliers,
            show_smooth=show_smooth,
            show_legend=(idx == 0),
            y_lim_override=global_res_lim,
        )
        fig.update_yaxes(title_text="y", row=row, col=1)

    fig.update_xaxes(title_text="x", row=n_stages, col=1)
    fig.update_xaxes(title_text="x", row=n_stages, col=2)
    fig.update_layout(
        height=max(360, 290 * n_stages),
        margin=dict(l=20, r=20, t=75, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.015, xanchor="right", x=1.0),
        hovermode="x unified",
    )
    return fig


def build_stage_inspector_fig(
    x: np.ndarray,
    y: np.ndarray,
    stages: list[DiscoveryStage],
    stage_idx: int,
    ref_outlier_idx: np.ndarray,
    standardized: bool = False,
    zoom_inliers: bool = True,
    show_smooth: bool = True,
) -> go.Figure:
    cur_stg = stages[stage_idx]
    cur_disp = _prepare_residual_display(
        x, y, cur_stg.state, standardized=standardized, zoom_inliers=zoom_inliers, ref_outlier_idx=ref_outlier_idx
    )

    if stage_idx == 0:
        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.10,
            row_heights=[0.55, 0.45],
            subplot_titles=(
                f"{cur_stg.label}: 초기 이론식 피팅",
                f"초기 잔차 (RMSE={fmt_num(cur_disp['rmse_in'], sig=4)}, DW={cur_stg.state.diag.durbin_watson:.2f})",
            ),
        )
        _add_fit_traces(fig, row=1, col=1, disp=cur_disp, fit_name="초기 이론식 f₀(x)", show_legend=True)
        _add_residual_traces(
            fig, row=2, col=1, disp=cur_disp, zoom_inliers=zoom_inliers, show_smooth=show_smooth, show_legend=True
        )
        fig.update_yaxes(title_text="y", row=1, col=1)
        fig.update_xaxes(title_text="x", row=2, col=1)
        fig.update_layout(
            height=620,
            margin=dict(l=20, r=20, t=70, b=25),
            legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1.0),
            hovermode="x unified",
        )
        return fig

    prev_stg = stages[stage_idx - 1]
    prev_disp = _prepare_residual_display(
        x, y, prev_stg.state, standardized=standardized, zoom_inliers=zoom_inliers, ref_outlier_idx=ref_outlier_idx
    )

    is_het_step = cur_stg.added_tag == "heteroscedastic"
    mid_title = (
        "② 이분산 노이즈 포락선 비교 (기존 상수 ±2σ vs 새 이분산 ±2σ(x))"
        if is_het_step
        else f"② 직전 단계 잔차에서 방금 포착·제거한 성분 Δf(x) [{cur_stg.description}]"
    )

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.38, 0.31, 0.31],
        subplot_titles=(
            f"① 피팅 비교: {prev_stg.label} → {cur_stg.label}",
            mid_title,
            f"③ 제거 직후 잔차 (RMSE={fmt_num(cur_disp['rmse_in'], sig=4)}, DW={cur_stg.state.diag.durbin_watson:.2f}, Lag1={cur_stg.state.diag.lag1_autocorr:+.2f})",
        ),
    )

    _add_fit_traces(
        fig,
        row=1,
        col=1,
        disp=cur_disp,
        fit_name=f"{cur_stg.label} 피팅",
        prev_y_pred_sorted=prev_disp["y_pred"],
        show_legend=True,
    )
    fig.update_yaxes(title_text="y", row=1, col=1)

    xs = prev_disp["xs"]
    if is_het_step:
        _add_residual_traces(
            fig,
            row=2,
            col=1,
            disp=prev_disp,
            zoom_inliers=zoom_inliers,
            show_smooth=False,
            show_legend=False,
            point_color="#7f8c8d",
            band_rgba="rgba(149, 165, 166, 0.14)",
        )
        new_band = 2.0 * cur_disp["sig"] if not standardized else np.full_like(xs, 2.0)
        fig.add_trace(
            go.Scatter(x=xs, y=new_band, mode="lines", name="새 이분산 +2σ(x)", line=dict(color="#e67e22", width=2.4)),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=xs, y=-new_band, mode="lines", name="새 이분산 -2σ(x)", showlegend=False, line=dict(color="#e67e22", width=2.4)
            ),
            row=2,
            col=1,
        )
        y_lim_mid = max(prev_disp["y_lim"], float(np.max(new_band)) * 1.15)
        fig.update_yaxes(range=[-y_lim_mid, y_lim_mid], row=2, col=1)
    else:
        delta_f = cur_disp["y_pred"] - prev_disp["y_pred"]
        delta_disp = delta_f / prev_disp["sig"] if standardized else delta_f
        y_lim_mid = max(prev_disp["y_lim"], float(np.max(np.abs(delta_disp))) * 1.18)
        _add_residual_traces(
            fig,
            row=2,
            col=1,
            disp=prev_disp,
            zoom_inliers=zoom_inliers,
            show_smooth=False,
            show_legend=False,
            point_color="#7f8c8d",
            band_rgba="rgba(149, 165, 166, 0.14)",
            y_lim_override=y_lim_mid,
        )
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=delta_disp,
                mode="lines",
                name="제거된 계통 성분 Δf(x)",
                line=dict(color="#d35400", width=2.8),
                hovertemplate="x=%{x:.4g}<br>Δf=%{y:+.4g}<extra></extra>",
            ),
            row=2,
            col=1,
        )

    _add_residual_traces(
        fig,
        row=3,
        col=1,
        disp=cur_disp,
        zoom_inliers=zoom_inliers,
        show_smooth=show_smooth,
        show_legend=True,
    )
    fig.update_xaxes(title_text="x", row=3, col=1)
    fig.update_layout(
        height=840,
        margin=dict(l=20, r=20, t=70, b=25),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        hovermode="x unified",
    )
    return fig


def build_init_vs_final_fig(
    x: np.ndarray,
    y: np.ndarray,
    init_state: FittedState,
    final_state: FittedState,
    standardized: bool = False,
    zoom_inliers: bool = True,
    show_smooth: bool = True,
    share_res_scale: bool = False,
) -> go.Figure:
    ref_out = final_state.diag.outlier_idx
    init_disp = _prepare_residual_display(
        x, y, init_state, standardized=standardized, zoom_inliers=zoom_inliers, ref_outlier_idx=ref_out
    )
    fin_disp = _prepare_residual_display(
        x, y, final_state, standardized=standardized, zoom_inliers=zoom_inliers, ref_outlier_idx=ref_out
    )
    shared_lim = max(init_disp["y_lim"], fin_disp["y_lim"]) if share_res_scale else None

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.075,
        row_heights=[0.44, 0.28, 0.28],
        subplot_titles=(
            "관측 데이터 vs 초기 이론식 f₀(x) vs 최종 역추적 모델 f(x) (±2σ 밴드)",
            f"초기 잔차 (보정 전 | RMSE={fmt_num(init_disp['rmse_in'], sig=4)}, DW={init_state.diag.durbin_watson:.2f})",
            f"최종 잔차 (보정 후 | RMSE={fmt_num(fin_disp['rmse_in'], sig=4)}, DW={final_state.diag.durbin_watson:.2f})",
        ),
    )

    _add_fit_traces(
        fig,
        row=1,
        col=1,
        disp=fin_disp,
        fit_name="최종 역추적 f(x)",
        prev_y_pred_sorted=init_disp["y_pred"],
        show_legend=True,
    )
    _add_residual_traces(
        fig,
        row=2,
        col=1,
        disp=init_disp,
        zoom_inliers=zoom_inliers,
        show_smooth=show_smooth,
        show_legend=False,
        point_color="#7f8c8d",
        band_rgba="rgba(149, 165, 166, 0.14)",
        y_lim_override=shared_lim,
    )
    _add_residual_traces(
        fig,
        row=3,
        col=1,
        disp=fin_disp,
        zoom_inliers=zoom_inliers,
        show_smooth=show_smooth,
        show_legend=True,
        y_lim_override=shared_lim,
    )

    fig.update_yaxes(title_text="y", row=1, col=1)
    fig.update_xaxes(title_text="x", row=3, col=1)
    fig.update_layout(
        height=820,
        margin=dict(l=20, r=20, t=70, b=25),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        hovermode="x unified",
    )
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
def _make_spec_df(param_names: list[str], preset_key: str | None = None, existing_df: pd.DataFrame | None = None) -> pd.DataFrame:
    preset_map = PRESET_SPECS[preset_key]["specs"] if preset_key in PRESET_SPECS else {}
    old_map: dict[str, dict] = {}
    if existing_df is not None and not existing_df.empty and "name" in existing_df.columns:
        for _, r in existing_df.iterrows():
            old_map[str(r["name"])] = dict(r)

    rows = []
    for name in param_names:
        if preset_key is not None and name in preset_map:
            cfg = preset_map[name]
            rows.append(
                {
                    "name": name,
                    "nominal": cfg["nominal"],
                    "tol_pct": cfg["tol_pct"],
                    "unit": cfg["unit"],
                    "fixed": bool(cfg["fixed"]),
                    "lower": cfg["lower"],
                    "upper": cfg["upper"],
                }
            )
        elif name in old_map:
            rows.append(old_map[name])
        else:
            rows.append(
                {
                    "name": name,
                    "nominal": "",
                    "tol_pct": "5",
                    "unit": "",
                    "fixed": False,
                    "lower": "",
                    "upper": "",
                }
            )
    return pd.DataFrame(rows)

# ======================================================================
# Lab-Report Ready Individual Analysis (Systematic Errors vs Missing Physics)
# ======================================================================
SYSTEMATIC_KINDS = {"x_offset", "const_offset", "linear_drift", "quad_drift", "gain_drift"}
MISSING_PHYSICS_KINDS = {"periodic", "gaussian_peak", "exp_background"}


def _safe_dw_lag1(r_in: np.ndarray) -> tuple[float, float]:
    if r_in.size < 4:
        return 2.0, 0.0
    dw = float(np.sum(np.diff(r_in) ** 2) / (np.sum(r_in**2) + 1e-30))
    rc = r_in - np.mean(r_in)
    lag1 = float(np.dot(rc[:-1], rc[1:]) / (np.dot(rc, rc) + 1e-30))
    return dw, lag1


def _stage_delta_metrics(stages: list[DiscoveryStage], tag: str) -> dict:
    for idx, stg in enumerate(stages):
        if stg.added_tag == tag and idx > 0:
            prev_st = stages[idx - 1].state
            cur_st = stg.state
            return {
                "d_evid": cur_st.log_evidence - prev_st.log_evidence,
                "d_elpd": cur_st.cv_elpd - prev_st.cv_elpd,
                "dw_stage_before": prev_st.diag.durbin_watson,
                "dw_stage_after": cur_st.diag.durbin_watson,
            }
    return {"d_evid": None, "d_elpd": None, "dw_stage_before": None, "dw_stage_after": None}


def _describe_systematic_item(
    ev: DiscoveryEvent,
    vals: list[float],
    stds: list[float],
    x_mid: float,
    x_half: float,
    dw_part: float,
    lag1_part: float,
    dw_fin: float,
    rms_part: float,
    rms_fin: float,
    rms_term: float,
    stage_meta: dict,
) -> tuple[str, str, str]:
    """계통오차 1건에 대한 (수식 LaTeX, 잔차 형태 요약, 결과보고서용 분석글) 생성"""
    red_pct = 100.0 * max(0.0, 1.0 - rms_fin / max(rms_part, 1e-30))
    v0, s0 = vals[0], stds[0]
    z0 = abs(v0) / max(s0, 1e-30)

    evid_txt = ""
    if stage_meta["d_evid"] is not None:
        evid_txt = (
            f" 또한 베이지안 모델 검증에서 $\\Delta\\ln Z = {stage_meta['d_evid']:+.2f}$, "
            f"$\\Delta\\text{{CV-ELPD}} = {stage_meta['d_elpd']:+.2f}$로 통계적 유의성이 확인되었다."
        )

    if ev.kind == "const_offset":
        direction = "양(+)" if v0 >= 0 else "음(-)"
        latex_eq = rf"\Delta y_{{\text{{off}}}} = {fmt_num(v0, 4, signed=True)} \pm {fmt_num(s0, 3)}"
        pattern = f"전 구간에 걸친 일정한 {direction} 방향 영점 편향(Baseline Shift)"
        prose = (
            f"**[잔차 구조 분석 — 상수 베이스라인 오프셋]**\n\n"
            f"부분 잔차 플롯에서 전 $x$ 구간에 걸쳐 잔차의 중심이 0이 아닌 {direction} 방향으로 일괄 치우친 평행 이동 구조가 관측되었다 "
            f"(격리 잔차 DW={dw_part:.2f}, Lag-1 자기상관={lag1_part:+.2f}). "
            f"추정된 오프셋은 $c_{{\\text{{off}}}} = {fmt_num(v0, 4, signed=True)} \\pm {fmt_num(s0, 3)}$ ($|z|={z0:.1f}$)이며, "
            f"이는 측정 계측기의 영점 교정 오차(Zero-offset) 또는 일정한 배경 신호(Dark current/DC bias)에 기인하는 계통오차로 해석된다. "
            f"해당 항 보정 시 인라이어 RMSE가 `{fmt_num(rms_part, 4)}`에서 `{fmt_num(rms_fin, 4)}`로 약 **{red_pct:.1f}% 감소**하였고 "
            f"잔차의 자기상관이 해소되었다(최종 DW={dw_fin:.2f}).{evid_txt}"
        )
    elif ev.kind == "linear_drift":
        trend = "단조 증가" if v0 >= 0 else "단조 감소"
        latex_eq = (
            rf"\Delta y_{{\text{{lin}}}}(x) = ({fmt_num(v0, 4, signed=True)} \pm {fmt_num(s0, 3)})"
            rf"(x - {fmt_num(x_mid, 4)})"
        )
        pattern = f"x 증가에 따른 선형 {trend} 추세(Linear Drift)"
        prose = (
            f"**[잔차 구조 분석 — 선형 드리프트]**\n\n"
            f"부분 잔차 플롯과 평활 추세선에서 $x$가 증가함에 따라 잔차가 0을 가로지르며 {trend}하는 뚜렷한 1차 기울기 경향성이 확인되었다 "
            f"(격리 잔차 DW={dw_part:.2f}, Lag-1={lag1_part:+.2f}). "
            f"추정된 드리프트 기울기는 $d_1 = {fmt_num(v0, 4, signed=True)} \\pm {fmt_num(s0, 3)}$ ($|z|={z0:.1f}$)로, "
            f"실험 진행 중 온도 변화에 따른 소자·센서 드리프트, 전원 출력의 완만한 변동, 또는 선형 배경 누설로 해석할 수 있다. "
            f"선형 드리프트 제거 후 인라이어 RMSE는 `{fmt_num(rms_part, 4)}` → `{fmt_num(rms_fin, 4)}` (**{red_pct:.1f}% 개선**)로 축소되었다.{evid_txt}"
        )
    elif ev.kind == "quad_drift":
        shape = "아래로 볼록(U자형)" if v0 >= 0 else "위로 볼록(∩자형)"
        latex_eq = (
            rf"\Delta y_{{\text{{quad}}}}(x) = ({fmt_num(v0, 4, signed=True)} \pm {fmt_num(s0, 3)})"
            rf"(x - {fmt_num(x_mid, 4)})^2"
        )
        pattern = f"양 끝단과 중앙의 부호가 엇갈리는 2차 곡률({shape}) 잔차 구조"
        prose = (
            f"**[잔차 구조 분석 — 2차 곡률 드리프트]**\n\n"
            f"부분 잔차 플롯에서 중앙 구간과 양 끝단 구간의 잔차 부호가 반전되는 {shape} 비선형 곡률 구조가 나타났다 "
            f"(격리 잔차 DW={dw_part:.2f}, Lag-1={lag1_part:+.2f}). "
            f"2차 계수는 $q_2 = {fmt_num(v0, 4, signed=True)} \\pm {fmt_num(s0, 3)}$ ($|z|={z0:.1f}$)로 추정되었으며, "
            f"이는 측정 범위 전반의 비선형 감도 저하, 열적 누적 드리프트, 또는 2차 근사 수준의 배경 곡률에 의한 계통오차로 볼 수 있다. "
            f"보정 후 RMSE는 `{fmt_num(rms_part, 4)}`에서 `{fmt_num(rms_fin, 4)}`로 **{red_pct:.1f}% 감소**하였다.{evid_txt}"
        )
    elif ev.kind == "x_offset":
        shift_dir = "좌측(-x)" if v0 >= 0 else "우측(+x)"
        latex_eq = rf"x \;\to\; x + \Delta x_0, \quad \Delta x_0 = {fmt_num(v0, 4, signed=True)} \pm {fmt_num(s0, 3)}"
        pattern = f"이론곡선 기울기(df/dx)에 비례해 부호가 교차하는 위상·축 영점 오차 패턴"
        prose = (
            f"**[잔차 구조 분석 — 독립변수 축 영점 오차 ($x$-offset)]**\n\n"
            f"부분 잔차 플롯에서 이론곡선의 기울기 $|df_0/dx|$가 큰 구간에서 잔차가 증폭되고 극값 전후로 부호가 반전되는 전형적인 축 이동(S자형/미분 비례) 시그니처가 관측되었다 "
            f"(격리 잔차 DW={dw_part:.2f}, Lag-1={lag1_part:+.2f}). "
            f"역추정된 축 이동량은 $\\Delta x_0 = {fmt_num(v0, 4, signed=True)} \\pm {fmt_num(s0, 3)}$ ($|z|={z0:.1f}$)이며, "
            f"측정 데이터의 $x$축 기준점이 이론 대비 {shift_dir} 방향으로 치우쳐 기록되었음(트리거 지연, 눈금 영점 오차, 주파수/시간 동기화 지연 등)을 시사한다. "
            f"축 영점 보정 시 신호 기여 RMS는 `{fmt_num(rms_term, 4)}`이며, RMSE가 `{fmt_num(rms_part, 4)}` → `{fmt_num(rms_fin, 4)}`로 **{red_pct:.1f}% 개선**되었다.{evid_txt}"
        )
    else:  # gain_drift
        gain_dir = "증가" if v0 >= 0 else "감소"
        latex_eq = (
            rf"f(x) = \left[1 + ({fmt_num(v0, 4, signed=True)} \pm {fmt_num(s0, 3)})"
            rf"\frac{{x - {fmt_num(x_mid, 4)}}}{{{fmt_num(x_half, 4)}}}\right] f_0(x)"
        )
        pattern = f"신호 크기 |f0(x)|에 비례해 x에 따라 감도가 {gain_dir}하는 승법적(Multiplicative) 잔차 패턴"
        prose = (
            f"**[잔차 구조 분석 — 이득 선형 드리프트 (Gain Drift)]**\n\n"
            f"부분 잔차의 진폭이 단순 덧셈 형태가 아니라 이론 신호의 크기 $f_0(x)$와 $(x - x_{{\\text{{mid}}}})$의 곱에 비례하여 변화하는 승법적 잔차 구조가 확인되었다 "
            f"(격리 잔차 DW={dw_part:.2f}, Lag-1={lag1_part:+.2f}). "
            f"구간 반폭 기준 이득 변화율은 $g_{{\\text{{drift}}}} = {fmt_num(v0, 4, signed=True)} \\pm {fmt_num(s0, 3)}$ ($|z|={z0:.1f}$, 양 끝단 간 약 {200.0 * abs(v0):.1f}% 감도 변화)로 추정되며, "
            f"증폭기 이득 드리프트, 프로브의 주파수/시간 의존 감쇠 특성 변화 등으로 해석된다. "
            f"이득 보정 후 RMSE가 `{fmt_num(rms_part, 4)}` → `{fmt_num(rms_fin, 4)}`로 **{red_pct:.1f}% 감소**하였다.{evid_txt}"
        )

    return latex_eq, pattern, prose


def _describe_missing_physics_item(
    ev: DiscoveryEvent,
    vals: list[float],
    stds: list[float],
    x_min: float,
    x_mid: float,
    rms_part: float,
    rms_fin: float,
    rms_term: float,
    stage_meta: dict,
) -> tuple[str, str, dict, str]:
    """누락된 물리항 1건에 대한 (일반 추정식 LaTeX, 수치 대입식 LaTeX, 핵심 물리량 dict, 보고서 분석글)"""
    red_pct = 100.0 * max(0.0, 1.0 - rms_fin / max(rms_part, 1e-30))
    evid_txt = ""
    if stage_meta["d_evid"] is not None:
        evid_txt = (
            f" (통계 검증: $\\Delta\\ln Z = {stage_meta['d_evid']:+.2f}$, "
            f"$\\Delta\\text{{CV-ELPD}} = {stage_meta['d_elpd']:+.2f}$)"
        )

    if ev.kind == "periodic":
        a_v, b_v, w_v = vals
        a_s, b_s, w_s = stds
        amp = float(np.hypot(a_v, b_v))
        phi = float(np.arctan2(b_v, a_v))
        period = float(2.0 * np.pi / max(abs(w_v), 1e-30))
        freq = float(abs(w_v) / (2.0 * np.pi))

        sym_latex = r"\Delta f_{\text{phys}}(x) = A \cos\!\left(\omega (x - x_{\text{mid}}) - \phi\right)"
        num_latex = (
            rf"\Delta f_{{\text{{phys}}}}(x) \approx {fmt_num(amp, 4)}"
            rf"\cos\!\left({fmt_num(w_v, 4)}(x - {fmt_num(x_mid, 4)}) - ({fmt_num(phi, 3)})\right)"
        )
        metrics = {
            "추정 형태": "조화 진동 / 주기 간섭항 (Sinusoidal)",
            "진폭 (A)": fmt_num(amp, 4),
            "각진동수 (ω)": f"{fmt_num(w_v, 4)} ± {fmt_num(w_s, 3)}",
            "주기 (T = 2π/ω)": fmt_num(period, 4),
            "진동수 (f = ω/2π)": fmt_num(freq, 4),
            "기여 RMS": fmt_num(rms_term, 4),
        }
        prose = (
            f"**[누락된 물리항 분석 — 주기 진동 / 간섭 성분 (`{ev.tag}`)]**\n\n"
            f"기본 이론식으로는 설명되지 않는 규칙적인 주기 진동 성분이 부분 잔차에서 분리되었다{evid_txt}. "
            f"추정된 물리항의 진폭은 $A = {fmt_num(amp, 4)}$, 각진동수는 $\\omega = {fmt_num(w_v, 4)} \\pm {fmt_num(w_s, 3)}$ "
            f"(주기 $T = {fmt_num(period, 4)}$, 진동수 $f = {fmt_num(freq, 4)}$)이며, "
            f"초기 모델에 포함되지 않은 외부 전자기 간섭(예: 전원 노이즈), 정상파·다중반사 간섭 무늬, 또는 결합 진동 모드의 영향으로 해석할 수 있다. "
            f"해당 물리항 반영 시 부분 잔차 RMSE가 `{fmt_num(rms_part, 4)}`에서 `{fmt_num(rms_fin, 4)}`로 **{red_pct:.1f}% 감소**하였다."
        )
    elif ev.kind == "gaussian_peak":
        A_v, mu_v, sig_v = vals
        A_s, mu_s, sig_s = stds
        fwhm = float(2.0 * np.sqrt(2.0 * np.log(2.0)) * abs(sig_v))
        polarity = "양(+)의 방출/공명 피크" if A_v >= 0 else "음(-)의 흡수/감쇠 딥(Dip)"

        sym_latex = r"\Delta f_{\text{phys}}(x) = A_{\text{pk}} \exp\!\left(-\frac{(x - \mu_{\text{pk}})^2}{2\sigma_{\text{pk}}^2}\right)"
        num_latex = (
            rf"\Delta f_{{\text{{phys}}}}(x) \approx {fmt_num(A_v, 4, signed=True)}"
            rf"\exp\!\left(-\frac{{(x - {fmt_num(mu_v, 4)})^2}}{{2 \cdot ({fmt_num(abs(sig_v), 4)})^2}}\right)"
        )
        metrics = {
            "추정 형태": f"국소 가우시안 피크 ({polarity})",
            "피크 중심 (μ)": f"{fmt_num(mu_v, 4)} ± {fmt_num(mu_s, 3)}",
            "피크 높이 (A)": f"{fmt_num(A_v, 4, signed=True)} ± {fmt_num(A_s, 3)}",
            "표준폭 (σ)": f"{fmt_num(abs(sig_v), 4)} ± {fmt_num(sig_s, 3)}",
            "반치폭 (FWHM)": fmt_num(fwhm, 4),
            "기여 RMS": fmt_num(rms_term, 4),
        }
        prose = (
            f"**[누락된 물리항 분석 — 국소 가우시안 피크 (`{ev.tag}`)]**\n\n"
            f"$x \\approx {fmt_num(mu_v, 4)} \\pm {fmt_num(mu_s, 3)}$ 부근에 국소적으로 집중된 {polarity} 구조가 탐지되었다{evid_txt}. "
            f"추정된 피크 크기는 $A_{{\\text{{pk}}}} = {fmt_num(A_v, 4, signed=True)} \\pm {fmt_num(A_s, 3)}$, "
            f"반치폭은 $\\text{{FWHM}} = {fmt_num(fwhm, 4)}$ ($\\sigma = {fmt_num(abs(sig_v), 4)}$)이며, "
            f"기생 공진(Parasitic resonance), 미고려 에너지 준위/스펙트럼 선, 또는 특정 구간에서의 국소 비선형 전이 현상일 가능성이 높다. "
            f"해당 항 포함 시 부분 잔차 RMSE가 `{fmt_num(rms_part, 4)}` → `{fmt_num(rms_fin, 4)}`로 **{red_pct:.1f}% 개선**되었다."
        )
    else:  # exp_background
        A_v, k_v = vals
        A_s, k_s = stds
        tau = float(1.0 / max(abs(k_v), 1e-30))

        sym_latex = r"\Delta f_{\text{phys}}(x) = A_{\text{bg}} \exp\!\left(-k_{\text{bg}}(x - x_{\min})\right)"
        num_latex = (
            rf"\Delta f_{{\text{{phys}}}}(x) \approx {fmt_num(A_v, 4, signed=True)}"
            rf"\exp\!\left(-{fmt_num(k_v, 4)}(x - {fmt_num(x_min, 4)})\right)"
        )
        metrics = {
            "추정 형태": "지수 감쇠 배경 / 과도응답항 (Exponential Decay)",
            "초기 진폭 (A_bg)": f"{fmt_num(A_v, 4, signed=True)} ± {fmt_num(A_s, 3)}",
            "감쇠율 (k_bg)": f"{fmt_num(k_v, 4)} ± {fmt_num(k_s, 3)}",
            "특성 스케일 (τ = 1/k)": fmt_num(tau, 4),
            "기여 RMS": fmt_num(rms_term, 4),
        }
        prose = (
            f"**[누락된 물리항 분석 — 지수 감쇠 배경항 (`{ev.tag}`)]**\n\n"
            f"구간 초입($x \\approx {fmt_num(x_min, 4)}$)에서 지수적으로 감쇠하는 미고려 물리 성분이 분리되었다{evid_txt}. "
            f"초기 진폭은 $A_{{\\text{{bg}}}} = {fmt_num(A_v, 4, signed=True)} \\pm {fmt_num(A_s, 3)}$, "
            f"감쇠율은 $k_{{\\text{{bg}}}} = {fmt_num(k_v, 4)} \\pm {fmt_num(k_s, 3)}$ (특성 스케일 $\\tau = 1/k = {fmt_num(tau, 4)}$)이며, "
            f"초기 충전/방전 과도응답(Transient), 열적 평형 도달 과정, 또는 2차 감쇠 채널이 누락된 결과로 해석할 수 있다. "
            f"반영 후 부분 잔차 RMSE가 `{fmt_num(rms_part, 4)}` → `{fmt_num(rms_fin, 4)}`로 **{red_pct:.1f}% 개선**되었다."
        )

    return sym_latex, num_latex, metrics, prose


def build_itemized_report_analyses(
    x: np.ndarray,
    y: np.ndarray,
    base_expr_free: sp.Expr,
    base_params: list[ParamSpec],
    discoverer: SymbolicPhysicsDiscoverer,
    init_state: FittedState,
    final_state: FittedState,
    stages: list[DiscoveryStage],
) -> dict:
    """탐지된 모든 항목을 계통오차 / 누락된 물리항으로 분리해 개별 부분잔차·수식·분석글 생성"""
    x_min, x_max = float(np.min(x)), float(np.max(x))
    x_mid = 0.5 * (x_min + x_max)
    x_half = max(0.5 * (x_max - x_min), 1e-15)

    order = np.argsort(x)
    xs = x[order]
    ys = y[order]
    y_fin_s = final_state.y_pred[order]
    sig_s = np.maximum(final_state.sigma_vec[order], 1e-30)

    out_mask = np.zeros(x.size, dtype=bool)
    out_mask[final_state.diag.outlier_idx] = True
    out_s = out_mask[order]
    in_s = ~out_s

    r_fin_s = ys - y_fin_s
    r_fin_in = r_fin_s[in_s] if np.any(in_s) else r_fin_s
    rms_fin = float(np.sqrt(np.mean(r_fin_in**2)))
    dw_fin, lag1_fin = _safe_dw_lag1(r_fin_in)

    fin_map = {p.name: float(v) for p, v in zip(final_state.param_specs, final_state.theta)}
    fin_std_map = {p.name: float(s) for p, s in zip(final_state.param_specs, final_state.theta_std)}

    systematic_items: list[dict] = []
    missing_physics_items: list[dict] = []

    for ev in final_state.events:
        other_events = [e for e in final_state.events if e.tag != ev.tag]
        expr_wo, _ = discoverer._build_ast(base_expr_free, base_params, other_events, x_mid, x_half, x_min)
        y_wo_s = eval_symbolic_expr(expr_wo, xs, fin_map)

        delta_f_s = y_fin_s - y_wo_s
        r_part_s = ys - y_wo_s
        r_part_in = r_part_s[in_s] if np.any(in_s) else r_part_s
        delta_in = delta_f_s[in_s] if np.any(in_s) else delta_f_s

        rms_part = float(np.sqrt(np.mean(r_part_in**2)))
        rms_term = float(np.sqrt(np.mean(delta_in**2)))
        dw_part, lag1_part = _safe_dw_lag1(r_part_in)

        if np.sum(in_s) >= 7:
            sm_sig = float(np.clip(np.sum(in_s) / 40.0, 1.2, 3.0))
            r_part_smooth = gaussian_filter1d(r_part_s[in_s], sigma=sm_sig)
        else:
            r_part_smooth = None

        vals = [fin_map[p.name] for p in ev.params]
        stds = [fin_std_map[p.name] for p in ev.params]
        stage_meta = _stage_delta_metrics(stages, ev.tag)

        common_pack = {
            "tag": ev.tag,
            "kind": ev.kind,
            "title": describe_event_tag(ev.tag),
            "xs": xs,
            "ys": ys,
            "in_s": in_s,
            "out_s": out_s,
            "y_fin_s": y_fin_s,
            "y_wo_s": y_wo_s,
            "delta_f_s": delta_f_s,
            "r_part_s": r_part_s,
            "r_part_smooth": r_part_smooth,
            "r_fin_s": r_fin_s,
            "sig_s": sig_s,
            "rms_part": rms_part,
            "rms_fin": rms_fin,
            "rms_term": rms_term,
            "dw_part": dw_part,
            "lag1_part": lag1_part,
            "dw_fin": dw_fin,
            "stage_meta": stage_meta,
        }

        if ev.kind in SYSTEMATIC_KINDS:
            latex_eq, pattern, prose = _describe_systematic_item(
                ev, vals, stds, x_mid, x_half, dw_part, lag1_part, dw_fin, rms_part, rms_fin, rms_term, stage_meta
            )
            common_pack.update({"latex_eq": latex_eq, "pattern": pattern, "prose": prose})
            systematic_items.append(common_pack)
        else:
            sym_latex, num_latex, metrics, prose = _describe_missing_physics_item(
                ev, vals, stds, x_min, x_mid, rms_part, rms_fin, rms_term, stage_meta
            )
            common_pack.update(
                {"sym_latex": sym_latex, "num_latex": num_latex, "metrics": metrics, "prose": prose}
            )
            missing_physics_items.append(common_pack)

    # 이분산 노이즈 구조도 계통오차(분산 구조) 항목으로 추가
    if final_state.heteroscedastic:
        s0 = float(np.exp(final_state.noise_params[0]))
        ex = float(final_state.noise_params[1])
        ey = float(final_state.noise_params[2])
        stage_meta = _stage_delta_metrics(stages, "heteroscedastic")
        dep_parts = []
        if abs(ex) >= 0.15:
            dep_parts.append(f"$x$ 증가에 따라 노이즈가 {'확대' if ex > 0 else '축소'} ($\\eta_x={ex:+.3f}$)")
        if abs(ey) >= 0.15:
            dep_parts.append(f"신호 크기 $|y|$에 비례해 노이즈가 {'확대' if ey > 0 else '축소'} ($\\eta_y={ey:+.3f}$)")
        dep_txt = ", ".join(dep_parts) if dep_parts else f"$\\eta_x={ex:+.3f}, \\eta_y={ey:+.3f}$의 분산 변동"

        het_prose = (
            f"**[잔차 구조 분석 — 이분산 노이즈 $\\sigma(x)$]**\n\n"
            f"최종 잔차의 평균 추세는 0 부근에 정렬되었으나, 잔차의 퍼짐 폭(분산)이 일정하지 않고 깔때기(Funnel) 형태로 변하는 이분산 구조가 확인되었다 "
            f"(Spearman $|r|$ vs $x$: $\\rho={final_state.diag.het_x_rho:+.2f}, p={final_state.diag.het_x_p:.3g}$ / "
            f"$|r|$ vs $|y|$: $\\rho={final_state.diag.het_y_rho:+.2f}, p={final_state.diag.het_y_p:.3g}$). "
            f"구체적으로 {dep_txt}되는 경향을 보이며, 측정 레인지 전환, 상대오차 지배 계측기 특성, 또는 샷 노이즈(Shot noise) 특성에 해당한다."
        )
        systematic_items.append(
            {
                "tag": "heteroscedastic",
                "kind": "heteroscedastic",
                "title": "이분산 노이즈 구조 σ(x)",
                "xs": xs,
                "in_s": in_s,
                "out_s": out_s,
                "r_fin_s": r_fin_s,
                "sig_s": sig_s,
                "latex_eq": (
                    rf"\sigma(x) = {fmt_num(s0, 4)} \cdot "
                    rf"\exp\!\left({ex:+.3f}\,\tilde{{x}} {ey:+.3f}\,|\tilde{{y}}|\right)"
                ),
                "pattern": "구간별 잔차 분산 폭이 변하는 이분산(Funnel) 구조",
                "prose": het_prose,
                "stage_meta": stage_meta,
            }
        )

    # 전체 마크다운 보고서 초안 조합
    md_lines = [
        "# 실험 데이터 계통오차 및 누락 물리항 개별 분석 보고서",
        "",
        f"- **초기 이론식:** `${sp.latex(init_state.expr)}$`",
        f"- **최종 역추적 수식:** `${sp.latex(final_state.expr)}$`",
        f"- **최종 잔차 진단:** 인라이어 RMSE = `{fmt_num(rms_fin, 4)}`, DW = `{dw_fin:.2f}`, Lag-1 = `{lag1_fin:+.2f}`",
        "",
        "## 1. 계통오차(Systematic Errors) 개별 분석",
    ]
    if systematic_items:
        for i, it in enumerate(systematic_items, 1):
            md_lines += [
                f"### 1.{i}. {it['title']}",
                f"- **잔차 플롯 형태:** {it['pattern']}",
                f"- **추정 보정식:** $${it['latex_eq']}$$",
                "",
                it["prose"],
                "",
            ]
    else:
        md_lines.append("- 통계적으로 유의한 추가 계통오차가 탐지되지 않았습니다.\n")

    md_lines.append("## 2. 누락된 물리항(Missing Physical Terms) 개별 분석")
    if missing_physics_items:
        for i, it in enumerate(missing_physics_items, 1):
            md_lines += [
                f"### 2.{i}. {it['title']}",
                f"- **추정 물리항 형태:** $${it['sym_latex']}$$",
                f"- **수치 대입식:** $${it['num_latex']}$$",
                "",
                it["prose"],
                "",
            ]
    else:
        md_lines.append("- 통계적으로 유의한 누락 물리항(주기 간섭·국소 피크·지수 배경)이 탐지되지 않았습니다.\n")

    return {
        "systematic_items": systematic_items,
        "missing_physics_items": missing_physics_items,
        "report_md": "\n".join(md_lines),
        "rms_fin": rms_fin,
        "dw_fin": dw_fin,
        "lag1_fin": lag1_fin,
    }


def build_systematic_item_fig(item: dict) -> go.Figure:
    """개별 계통오차용 그래프: 상단=격리 잔차+추세선+계통모델, 하단=보정 후 최종 잔차"""
    xs = item["xs"]
    in_s = item["in_s"]
    sig_s = item["sig_s"]

    if item["kind"] == "heteroscedastic":
        r_fin = item["r_fin_s"]
        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.10,
            subplot_titles=(
                "① 최종 잔차 분포와 추정된 이분산 ±2σ(x) 포락선",
                "② 잔차 크기 |r(x)| 추세 vs 추정 표준편차 2σ(x)",
            ),
        )
        fig.add_trace(
            go.Scatter(
                x=np.concatenate([xs, xs[::-1]]),
                y=np.concatenate([2.0 * sig_s, (-2.0 * sig_s)[::-1]]),
                fill="toself",
                fillcolor="rgba(230, 126, 34, 0.16)",
                line=dict(color="#e67e22", width=1.6),
                name="이분산 ±2σ(x) 밴드",
            ),
            row=1,
            col=1,
        )
        fig.add_hline(y=0.0, line_dash="dot", line_color="#7f8c8d", row=1, col=1)
        fig.add_trace(
            go.Scatter(
                x=xs[in_s],
                y=r_fin[in_s],
                mode="markers",
                name="최종 인라이어 잔차",
                marker=dict(size=5.5, color="#2980b9", opacity=0.8),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=xs[in_s],
                y=np.abs(r_fin[in_s]),
                mode="markers",
                name="|r(x)|",
                marker=dict(size=5.0, color="#7f8c8d", opacity=0.65),
            ),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=2.0 * sig_s,
                mode="lines",
                name="2σ(x) 포락선",
                line=dict(color="#e67e22", width=2.4),
            ),
            row=2,
            col=1,
        )
        fig.update_yaxes(title_text="잔차 (y - f)", row=1, col=1)
        fig.update_yaxes(title_text="|잔차|", row=2, col=1)
        fig.update_xaxes(title_text="x", row=2, col=1)
        fig.update_layout(
            height=560,
            margin=dict(l=20, r=20, t=55, b=25),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
            hovermode="x unified",
        )
        return fig

    r_part = item["r_part_s"]
    delta_f = item["delta_f_s"]
    r_fin = item["r_fin_s"]

    y_lim1 = max(
        float(np.max(np.abs(r_part[in_s]))) * 1.25 if np.any(in_s) else 1.0,
        float(np.max(np.abs(delta_f) + 2.0 * sig_s)) * 1.12,
        1e-15,
    )
    y_lim2 = max(
        float(np.max(np.abs(r_fin[in_s]))) * 1.25 if np.any(in_s) else 1.0,
        float(np.max(2.0 * sig_s)) * 1.15,
        1e-15,
    )

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        row_heights=[0.58, 0.42],
        subplot_titles=(
            f"① [{item['title']}] 제거 전 부분 잔차 & 경향성 (DW={item['dw_part']:.2f}, RMSE={fmt_num(item['rms_part'], 4)})",
            f"② 해당 계통오차 보정 후 최종 잔차 (DW={item['dw_fin']:.2f}, RMSE={fmt_num(item['rms_fin'], 4)})",
        ),
    )

    fig.add_trace(
        go.Scatter(
            x=np.concatenate([xs, xs[::-1]]),
            y=np.concatenate([delta_f + 2.0 * sig_s, (delta_f - 2.0 * sig_s)[::-1]]),
            fill="toself",
            fillcolor="rgba(142, 68, 173, 0.14)",
            line=dict(color="rgba(255,255,255,0)"),
            name="계통 추세 ±2σ 밴드",
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    fig.add_hline(y=0.0, line_dash="dot", line_color="#7f8c8d", row=1, col=1)
    fig.add_trace(
        go.Scatter(
            x=xs[in_s],
            y=r_part[in_s],
            mode="markers",
            name="부분 잔차 (y - f₋ₖ)",
            marker=dict(size=5.5, color="#34495e", opacity=0.72),
        ),
        row=1,
        col=1,
    )
    if item["r_part_smooth"] is not None:
        fig.add_trace(
            go.Scatter(
                x=xs[in_s],
                y=item["r_part_smooth"],
                mode="lines",
                name="잔차 평활 추세선 (경향성)",
                line=dict(color="#e67e22", width=2.2, dash="dash"),
            ),
            row=1,
            col=1,
        )
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=delta_f,
            mode="lines",
            name="추정된 계통오차 성분 Δfₖ(x)",
            line=dict(color="#8e44ad", width=2.6),
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=np.concatenate([xs, xs[::-1]]),
            y=np.concatenate([2.0 * sig_s, (-2.0 * sig_s)[::-1]]),
            fill="toself",
            fillcolor="rgba(41, 128, 185, 0.14)",
            line=dict(color="rgba(255,255,255,0)"),
            name="최종 ±2σ 밴드",
            hoverinfo="skip",
        ),
        row=2,
        col=1,
    )
    fig.add_hline(y=0.0, line_dash="dot", line_color="#7f8c8d", row=2, col=1)
    fig.add_trace(
        go.Scatter(
            x=xs[in_s],
            y=r_fin[in_s],
            mode="markers",
            name="보정 후 잔차",
            marker=dict(size=5.5, color="#2980b9", opacity=0.8),
        ),
        row=2,
        col=1,
    )

    fig.update_yaxes(range=[-y_lim1, y_lim1], title_text="부분 잔차", row=1, col=1)
    fig.update_yaxes(range=[-y_lim2, y_lim2], title_text="최종 잔차", row=2, col=1)
    fig.update_xaxes(title_text="x", row=2, col=1)
    fig.update_layout(
        height=580,
        margin=dict(l=20, r=20, t=55, b=25),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        hovermode="x unified",
    )
    return fig


def build_missing_physics_item_fig(item: dict) -> go.Figure:
    """개별 누락 물리항용 그래프: 상단=격리된 물리항 추정곡선 vs 부분잔차, 하단=전체 곡선 기여 비교"""
    xs = item["xs"]
    ys = item["ys"]
    in_s = item["in_s"]
    r_part = item["r_part_s"]
    delta_f = item["delta_f_s"]
    sig_s = item["sig_s"]

    y_lim1 = max(
        float(np.max(np.abs(r_part[in_s]))) * 1.25 if np.any(in_s) else 1.0,
        float(np.max(np.abs(delta_f) + 2.0 * sig_s)) * 1.12,
        1e-15,
    )

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        row_heights=[0.54, 0.46],
        subplot_titles=(
            f"① 분리된 누락 물리항 Δf_phys(x) 추정 곡선 vs 부분 잔차 (기여 RMS={fmt_num(item['rms_term'], 4)})",
            "② 전체 데이터에서 해당 물리항 포함 전(점선) vs 포함 후(실선) 비교",
        ),
    )

    fig.add_trace(
        go.Scatter(
            x=np.concatenate([xs, xs[::-1]]),
            y=np.concatenate([delta_f + 2.0 * sig_s, (delta_f - 2.0 * sig_s)[::-1]]),
            fill="toself",
            fillcolor="rgba(211, 84, 0, 0.14)",
            line=dict(color="rgba(255,255,255,0)"),
            name="추정 물리항 ±2σ",
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    fig.add_hline(y=0.0, line_dash="dot", line_color="#7f8c8d", row=1, col=1)
    fig.add_trace(
        go.Scatter(
            x=xs[in_s],
            y=r_part[in_s],
            mode="markers",
            name="격리된 잔차 신호 (y - f₋ₖ)",
            marker=dict(size=5.5, color="#34495e", opacity=0.72),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=delta_f,
            mode="lines",
            name="추정된 누락 물리항 Δf_phys(x)",
            line=dict(color="#d35400", width=2.8),
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=xs[in_s],
            y=ys[in_s],
            mode="markers",
            name="관측값 (Inliers)",
            marker=dict(size=5.0, color="#2c3e50", opacity=0.6),
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=item["y_wo_s"],
            mode="lines",
            name="해당 물리항 제외 모델 f₋ₖ(x)",
            line=dict(color="#95a5a6", width=2.0, dash="dash"),
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=item["y_fin_s"],
            mode="lines",
            name="최종 모델 f(x)",
            line=dict(color="#1f77b4", width=2.5),
        ),
        row=2,
        col=1,
    )

    fig.update_yaxes(range=[-y_lim1, y_lim1], title_text="Δf_phys(x)", row=1, col=1)
    fig.update_yaxes(title_text="y", row=2, col=1)
    fig.update_xaxes(title_text="x", row=2, col=1)
    fig.update_layout(
        height=600,
        margin=dict(l=20, r=20, t=55, b=25),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        hovermode="x unified",
    )
    return fig


def render_lab_report_tab(res: dict) -> None:
    """결과보고서 바로 활용 가능한 계통오차·누락 물리항 1:1 개별 분석 탭 렌더링"""
    pack = build_itemized_report_analyses(
        x=res["x"],
        y=res["y"],
        base_expr_free=res["base_expr_free"],
        base_params=res["base_params"],
        discoverer=res["discoverer"],
        init_state=res["init_state"],
        final_state=res["final_state"],
        stages=res["stages"],
    )
    sys_items = pack["systematic_items"]
    phys_items = pack["missing_physics_items"]

    c1, c2, c3 = st.columns([1, 1, 1.4])
    c1.metric("탐지된 계통오차", f"{len(sys_items)}건")
    c2.metric("탐지된 누락 물리항", f"{len(phys_items)}건")
    c3.download_button(
        "📑 보고서용 개별 분석 초안 다운로드 (.md)",
        data=pack["report_md"].encode("utf-8"),
        file_name="lab_report_error_physics_analysis.md",
        mime="text/markdown",
        use_container_width=True,
    )

    st.divider()
    st.subheader("1. 계통오차(Systematic Errors) 개별 분석")
    if not sys_items:
        st.info("통계적으로 유의한 계통오차(오프셋·드리프트·영점오차·이분산)가 탐지되지 않았습니다.")
    else:
        for idx, it in enumerate(sys_items, 1):
            with st.container(border=True):
                st.markdown(f"#### 1.{idx}. {it['title']}")
                st.markdown(f"**잔차 플롯 형태:** {it['pattern']}")
                st.latex(it["latex_eq"])
                st.plotly_chart(
                    build_systematic_item_fig(it),
                    use_container_width=True,
                    key=f"sys_item_fig_{idx}_{it['tag']}",
                )
                st.markdown(it["prose"])
                with st.expander("복사용 분석글 원문 보기"):
                    st.code(it["prose"], language="markdown")

    st.divider()
    st.subheader("2. 누락된 물리항(Missing Physical Terms) 개별 분석")
    if not phys_items:
        st.info("통계적으로 유의한 누락 물리항(주기 간섭·국소 피크·지수 배경)이 탐지되지 않았습니다.")
    else:
        for idx, it in enumerate(phys_items, 1):
            with st.container(border=True):
                st.markdown(f"#### 2.{idx}. {it['title']}")
                col_eq1, col_eq2 = st.columns(2)
                with col_eq1:
                    st.caption("추정 물리항 일반 형태")
                    st.latex(it["sym_latex"])
                with col_eq2:
                    st.caption("수치 대입 추정식")
                    st.latex(it["num_latex"])

                st.dataframe(
                    pd.DataFrame([it["metrics"]]),
                    use_container_width=True,
                    hide_index=True,
                )
                st.plotly_chart(
                    build_missing_physics_item_fig(it),
                    use_container_width=True,
                    key=f"phys_item_fig_{idx}_{it['tag']}",
                )
                st.markdown(it["prose"])
                with st.expander("복사용 분석글 원문 보기"):
                    st.code(it["prose"], language="markdown")

def main() -> None:
    st.set_page_config(
        page_title="Symbolic Physics & Component Error Analyzer",
        page_icon="🔬",
        layout="wide",
    )

    st.title("🔬 Symbolic Physics & Component Error Analyzer")
    st.caption(
        "이론 수식과 실제 사용한 소자 스펙(Nominal·허용오차)을 입력하고 실험 데이터를 업로드하면, "
        "외부 계통오차를 분리한 뒤 편향이 제거된 최적 파라미터와 소자 스펙을 비교해 소자 오차를 정밀 진단합니다."
    )

    # ------------------------------------------------------------------
    # Sidebar: 데이터 입력 및 분석 옵션
    # ------------------------------------------------------------------
    with st.sidebar:
        st.header("1. 실험 데이터 입력")
        data_source = st.radio(
            "입력 방식 선택",
            [
                "내장 데모 1: RLC 공진 회로 (소자 오차 + 계통오차)",
                "내장 데모 2: 감쇠 진동 (5종 계통오차)",
                "CSV / TXT 파일 업로드",
                "표 데이터 직접 붙여넣기",
            ],
            index=0,
        )

        # 데모 전환 시 수식 및 스펙 프리셋 자동 동기화
        if st.session_state.get("last_data_source") != data_source:
            st.session_state["last_data_source"] = data_source
            if data_source.startswith("내장 데모 1"):
                st.session_state["expr_input"] = PRESET_SPECS["RLC"]["expr"]
                _, p_names = parse_theory_expr(PRESET_SPECS["RLC"]["expr"])
                st.session_state["spec_df"] = _make_spec_df(p_names, preset_key="RLC")
                st.session_state["spec_sig"] = tuple(p_names)
            elif data_source.startswith("내장 데모 2"):
                st.session_state["expr_input"] = PRESET_SPECS["DAMPED"]["expr"]
                _, p_names = parse_theory_expr(PRESET_SPECS["DAMPED"]["expr"])
                st.session_state["spec_df"] = _make_spec_df(p_names, preset_key="DAMPED")
                st.session_state["spec_sig"] = tuple(p_names)

        df_raw: pd.DataFrame | None = None
        if data_source.startswith("내장 데모 1"):
            demo_seed = st.number_input("데모 랜덤 시드", min_value=0, max_value=999999, value=2026, step=1)
            df_raw = generate_rlc_demo_data(int(demo_seed))
            st.info(
                "주입된 실제 소자 오차 & 계통오차:\n"
                "• `V0 = 5V` (고정)\n"
                "• `R = 54.5 Ω` (+9%, 스펙 50Ω ±5% **이탈**)\n"
                "• `L = 10.2 mH` (+2%, 스펙 10mH ±5% **정상**)\n"
                "• `C = 0.87 µF` (-13%, 스펙 1µF ±10% **이탈**)\n"
                "• 외부 오차: DC 오프셋 + 선형 드리프트 + 글리치 3개"
            )
        elif data_source.startswith("내장 데모 2"):
            demo_seed = st.number_input("데모 랜덤 시드", min_value=0, max_value=999999, value=2026, step=1)
            df_raw = generate_damped_demo_data(int(demo_seed))
            st.info(
                "주입된 숨김 계통오차:\n"
                "• 영점 오차 `dx0 = +0.22`\n"
                "• 선형 드리프트 `+0.18*(x-4)`\n"
                "• 주기 간섭 `w = 7.5`\n"
                "• 이분산 노이즈 + 글리치 5개"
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
                placeholder="500, 0.0147\n600, 0.0185\n...",
            )
            if pasted.strip():
                try:
                    df_try = pd.read_csv(io.StringIO(pasted), sep=r"[\s,;]+", engine="python", header=None)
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
        x_col_name = "x"
        y_col_name = "y"
        if df_raw is not None and df_raw.shape[1] >= 2:
            cols = list(df_raw.columns)
            c1, c2 = st.columns(2)
            x_col_name = c1.selectbox("독립변수 x 열", cols, index=0)
            y_col_name = c2.selectbox("측정값 y 열", cols, index=1)
            df_num = pd.DataFrame(
                {
                    "x": pd.to_numeric(df_raw[x_col_name], errors="coerce"),
                    "y": pd.to_numeric(df_raw[y_col_name], errors="coerce"),
                }
            ).dropna()
            x_arr = df_num["x"].to_numpy(dtype=float)
            y_arr = df_num["y"].to_numpy(dtype=float)
            st.caption(f"유효 데이터 포인트: **{len(x_arr)}개**")

        st.divider()
        st.header("2. 분석 모드 & 탐색 옵션")
        enable_sys_discovery = st.checkbox(
            "외부 계통오차 자동 분리 (편향 제거)",
            value=True,
            help="켜면 영점 오차·드리프트·주기 간섭 등을 분리해 소자 파라미터 편향을 복원합니다. 끄면 입력한 이론식 단독으로만 소자 오차를 피팅합니다.",
        )
        enable_het_check = st.checkbox("이분산 노이즈 σ(x) 검증", value=True)

        with st.expander("고급 하이퍼파라미터 설정", expanded=False):
            nu = st.slider("Student-t 자유도 (ν)", 1.5, 30.0, 4.0, 0.5)
            sobol_pow = st.slider("Sobol 표본 수 (2^m)", 4, 9, 7, 1)
            top_k = st.slider("멀티스타트 후보 수 (top_k)", 2, 12, 6, 1)
            n_folds = st.slider("K-Fold 교차검증 수", 3, 10, 5, 1)
            max_rounds = st.slider("최대 전방 탐색 라운드", 1, 8, 6, 1)
            min_delta_evidence = st.number_input("최소 Δ Log-Evidence", 0.5, 20.0, 4.0, 0.5)
            min_delta_elpd = st.number_input("최소 Δ CV-ELPD", 0.1, 20.0, 1.5, 0.5)
            max_param_corr = st.slider("최대 허용 파라미터 상관", 0.70, 0.99, 0.96, 0.01)
            min_deff_ratio = st.slider("최소 신규 유효 자유도 비율", 0.10, 0.95, 0.55, 0.05)
            seed = st.number_input("탐색 시드", 0, 999999, 42, 1)

    # ------------------------------------------------------------------
    # Main Area: 이론 수식 & 소자 스펙 입력
    # ------------------------------------------------------------------
    col_expr, col_preview = st.columns([1.35, 1.0], gap="large")

    with col_expr:
        st.subheader("이론 수식 & 사용 소자 스펙 입력")
        if "expr_input" not in st.session_state:
            st.session_state["expr_input"] = PRESET_SPECS["RLC"]["expr"]

        expr_str = st.text_input(
            "이론 수식 f₀(x) (독립변수는 반드시 `x` 사용, 거듭제곱 `**` 또는 `^` 가능)",
            key="expr_input",
            help="사용 가능 함수: exp, log, sqrt, sin, cos, tan, sinh, cosh, tanh, abs, pi (자연상수는 exp(...) 사용)",
        )

        parsed_ok = False
        specs_valid = False
        raw_base_expr: sp.Expr | None = None
        param_names: list[str] = []
        try:
            raw_base_expr, param_names = parse_theory_expr(expr_str)
            st.latex(r"f_0(x) = " + sp.latex(raw_base_expr))
            parsed_ok = True
        except Exception as e:
            st.error(f"수식 파싱 오류: {e}")

        comp_specs: list[ComponentSpec] = []
        if parsed_ok:
            key_sig = tuple(param_names)
            if st.session_state.get("spec_sig") != key_sig or "spec_df" not in st.session_state:
                st.session_state["spec_df"] = _make_spec_df(
                    param_names,
                    preset_key=None,
                    existing_df=st.session_state.get("spec_df"),
                )
                st.session_state["spec_sig"] = key_sig

            st.markdown(
                "**사용 소자 스펙표** — 공학 접두사(`10m`, `1u`, `4.7k`, `100n`) 및 지수 표기(`1e-6`) 지원. "
                "`하한/상한`을 비워두면 **스펙값 기준으로 자동 설정**됩니다."
            )
            edited_df = st.data_editor(
                st.session_state["spec_df"],
                hide_index=True,
                use_container_width=True,
                disabled=["name"],
                column_config={
                    "name": st.column_config.TextColumn("소자(심볼)"),
                    "nominal": st.column_config.TextColumn("스펙값 (Nominal)", help="예: 50, 10m, 1u, 1e-6"),
                    "tol_pct": st.column_config.TextColumn("허용오차 (±%)", help="예: 5 (±5% 의미)"),
                    "unit": st.column_config.TextColumn("단위", help="예: Ω, H, F, V"),
                    "fixed": st.column_config.CheckboxColumn("고정", help="이미 알고 있는 값(예: 입력전압)은 체크"),
                    "lower": st.column_config.TextColumn("하한 (비우면 자동)"),
                    "upper": st.column_config.TextColumn("상한 (비우면 자동)"),
                },
                key="spec_editor",
            )

            specs_valid = True
            for _, row in edited_df.iterrows():
                p_name = str(row["name"])
                is_fixed = bool(row["fixed"])
                unit_s = "" if pd.isna(row["unit"]) else str(row["unit"]).strip()
                try:
                    nom_v = parse_eng_number(row["nominal"], f"`{p_name}` 스펙값")
                    tol_v = parse_eng_number(row["tol_pct"], f"`{p_name}` 허용오차")
                    lo_v = parse_eng_number(row["lower"], f"`{p_name}` 하한")
                    hi_v = parse_eng_number(row["upper"], f"`{p_name}` 상한")
                except ValueError as err:
                    specs_valid = False
                    st.error(str(err))
                    continue

                if is_fixed and nom_v is None:
                    specs_valid = False
                    st.error(f"`{p_name}`을(를) 고정(Fixed)하려면 스펙값(Nominal)을 반드시 입력해야 합니다.")
                    continue
                if tol_v is not None and tol_v < 0:
                    specs_valid = False
                    st.error(f"`{p_name}`의 허용오차(%)는 0 이상이어야 합니다.")
                    continue

                cs = ComponentSpec(
                    name=p_name,
                    nominal=nom_v,
                    tol_pct=tol_v,
                    unit=unit_s,
                    lower=lo_v,
                    upper=hi_v,
                    init=nom_v,
                    fixed=is_fixed,
                )
                if not is_fixed:
                    lo_eff, hi_eff = auto_bounds_from_spec(cs)
                    if not (np.isfinite(lo_eff) and np.isfinite(hi_eff)) or lo_eff >= hi_eff:
                        specs_valid = False
                        st.error(f"`{p_name}`의 탐색 하한({fmt_num(lo_eff)})은 상한({fmt_num(hi_eff)})보다 작아야 합니다.")
                        continue
                comp_specs.append(cs)

    with col_preview:
        st.subheader("입력 데이터 vs 스펙 이론곡선 미리보기")
        if x_arr is not None and y_arr is not None and len(x_arr) > 0:
            order_p = np.argsort(x_arr)
            fig_pre = go.Figure()
            fig_pre.add_trace(
                go.Scatter(
                    x=x_arr[order_p],
                    y=y_arr[order_p],
                    mode="markers",
                    name="측정 데이터",
                    marker=dict(size=5.5, color="#2c3e50"),
                )
            )
            if parsed_ok and specs_valid and raw_base_expr is not None and all(c.nominal is not None for c in comp_specs):
                spec_vals = {c.name: float(c.nominal) for c in comp_specs}
                y_pre_spec = eval_symbolic_expr(raw_base_expr, x_arr[order_p], spec_vals)
                if np.all(np.isfinite(y_pre_spec)):
                    fig_pre.add_trace(
                        go.Scatter(
                            x=x_arr[order_p],
                            y=y_pre_spec,
                            mode="lines",
                            name="스펙 이론곡선 f₀(x; θ_spec)",
                            line=dict(color="#27ae60", width=2.2, dash="dash"),
                        )
                    )
            fig_pre.update_layout(
                height=340,
                margin=dict(l=15, r=15, t=20, b=30),
                xaxis_title=x_col_name,
                yaxis_title=y_col_name,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
            )
            st.plotly_chart(fig_pre, use_container_width=True)
        else:
            st.warning("좌측 사이드바에서 실험 데이터를 선택하거나 업로드하세요.")

    # ------------------------------------------------------------------
    # 실행 버튼
    # ------------------------------------------------------------------
    can_run = (
        parsed_ok
        and specs_valid
        and raw_base_expr is not None
        and x_arr is not None
        and y_arr is not None
        and len(x_arr) >= max(15, n_folds * 3)
    )
    if x_arr is not None and len(x_arr) < max(15, n_folds * 3):
        st.warning(f"교차검증 및 잔차 진단을 위해 최소 {max(15, n_folds * 3)}개 이상의 데이터 포인트가 필요합니다.")

    run_btn = st.button("🚀 소자 오차 & 계통오차 정밀 분석 실행", type="primary", disabled=not can_run, use_container_width=True)

    if run_btn and raw_base_expr is not None and x_arr is not None and y_arr is not None:
        # 고정 소자를 이론식에 대입하고, 자유 소자만 최적화 대상으로 변환
        fixed_subs = {
            sp.Symbol(cs.name, real=True): sp.Float(float(cs.nominal))
            for cs in comp_specs
            if cs.fixed and cs.nominal is not None
        }
        base_expr_free = raw_base_expr.subs(fixed_subs)
        free_param_specs: list[ParamSpec] = []
        for cs in comp_specs:
            if not cs.fixed:
                bounds = auto_bounds_from_spec(cs)
                free_param_specs.append(
                    ParamSpec(
                        name=cs.name,
                        bounds=bounds,
                        init=cs.nominal,
                        origin="base",
                        nominal=cs.nominal,
                        tol_pct=cs.tol_pct,
                        unit=cs.unit,
                    )
                )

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

        with st.status("소자 파라미터 최적화 및 계통오차 분리 분석 진행 중...", expanded=True) as status:
            def on_progress(msg: str) -> None:
                st.write(msg)

            init_state, final_state = discoverer.discover(
                x_arr,
                y_arr,
                base_expr_free,
                free_param_specs,
                enable_sys_discovery=enable_sys_discovery,
                enable_het_check=enable_het_check,
                progress_callback=on_progress,
            )
            status.update(label="분석 완료!", state="complete", expanded=False)

        comp_analysis = analyze_component_errors(
            x_arr, y_arr, raw_base_expr, comp_specs, init_state, final_state
        )
        report_txt = discoverer.format_report(x_arr, y_arr, init_state, final_state, comp_analysis=comp_analysis)

        st.session_state["last_result"] = {
            "x": x_arr,
            "y": y_arr,
            "raw_base_expr": raw_base_expr,
            "base_expr_free": base_expr_free,
            "base_params": list(free_param_specs),
            "comp_specs": list(comp_specs),
            "discoverer": discoverer,
            "init_state": init_state,
            "final_state": final_state,
            "comp_analysis": comp_analysis,
            "stages": list(discoverer.stages),
            "history": list(discoverer.history),
            "report_txt": report_txt,
        }
        st.session_state.pop("custom_subset_result", None)

    # ------------------------------------------------------------------
    # 분석 결과 대시보드
    # ------------------------------------------------------------------
    if "last_result" in st.session_state:
        res = st.session_state["last_result"]
        x_r: np.ndarray = res["x"]
        y_r: np.ndarray = res["y"]
        init_st: FittedState = res["init_state"]
        fin_st: FittedState = res["final_state"]
        comp_an: dict = res["comp_analysis"]
        stages: list[DiscoveryStage] = res["stages"]
        ref_out_idx = fin_st.diag.outlier_idx

        st.divider()
        st.header("📊 분석 결과 대시보드")

        # 식별성/공선성 경고가 있으면 최상단에 강조 표시
        for w_msg in comp_an["identifiability_warnings"]:
            st.warning(f"⚠️ **소자 식별성 경고:** {w_msg}")

        # KPI 요약 카드
        out_of_spec_cnt = sum(1 for r in comp_an["rows"] if "이탈" in r["판정"])
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("스펙 이탈 소자", f"{out_of_spec_cnt}개")
        m2.metric(
            "Log-Evidence",
            f"{fin_st.log_evidence:.2f}",
            f"{fin_st.log_evidence - init_st.log_evidence:+.2f}",
        )
        m3.metric(
            "K-Fold CV ELPD",
            f"{fin_st.cv_elpd:.2f}",
            f"{fin_st.cv_elpd - init_st.cv_elpd:+.2f}",
        )
        m4.metric("잔차 Durbin-Watson", f"{fin_st.diag.durbin_watson:.2f}", help="2.0에 가까울수록 잔여 계통오차 없음")
        m5.metric("탐지된 이상치", f"{len(ref_out_idx)}개", "이분산" if fin_st.heteroscedastic else "동분산")

        # 역추적 수식 표시
        with st.expander("역추적된 완전 수식 보기", expanded=False):
            sub_map = {
                sp.Symbol(p.name, real=True): sp.Float(val, 5)
                for p, val in zip(fin_st.param_specs, fin_st.theta)
            }
            st.markdown("**기호 수식 $f(x)$**")
            st.latex(r"f(x) = " + sp.latex(fin_st.expr))
            st.markdown("**수치 대입식**")
            st.latex(r"f(x) \approx " + sp.latex(fin_st.expr.subs(sub_map)))
            st.code(f"SymPy 표현식: {fin_st.expr}", language="python")

        # 공통 잔차 플롯 컨트롤 바
        with st.container(border=True):
            rc1, rc2, rc3, rc4 = st.columns([1.3, 1.3, 1.0, 1.0])
            res_mode = rc1.radio(
                "잔차 스케일",
                ["원시 잔차 (y - f)", "표준화 잔차 (r / σ)"],
                horizontal=True,
                key="global_res_mode",
            )
            standardized = res_mode == "표준화 잔차 (r / σ)"
            zoom_inliers = rc2.checkbox(
                "인라이어 기준 Y축 자동 확대",
                value=True,
                key="global_zoom_inliers",
            )
            show_smooth = rc3.checkbox("잔차 평활 추세선", value=True, key="global_show_smooth")
            share_res_scale = rc4.checkbox("단계 간 잔차 Y축 통일", value=False, key="global_share_scale")
        
        tab_comp, tab_lab, tab_steps, tab_plot, tab_param, tab_budget, tab_report = st.tabs(
            [
                "🔧 소자 스펙 오차 분석",
                "📑 보고서용 개별 분석 (계통오차·누락항)",
                "🪜 단계별 계통오차 제거",
                "📈 초기 vs 최종 비교",
                "🧮 파라미터 상관·VIF",
                "⚖️ 분산·이상치 분해",
                "📝 전체 리포트 & 다운로드",
            ]
        )


        # --------------------------------------------------------------
        # Tab 1: 소자 스펙 오차 분석 (핵심 신규 탭)
        # --------------------------------------------------------------
        with tab_comp:
            st.subheader("1. 소자별 스펙 대비 오차 판정표")
            st.caption(
                "외부 계통오차를 분리한 뒤 추정한 **최종 최적값**을 스펙값과 비교합니다. "
                "`초기 오차 (%)`와 `상대 오차 (%)`의 차이는 외부 계통오차가 유발했던 거짓 소자 편향입니다."
            )
            st.dataframe(pd.DataFrame(comp_an["rows"]), use_container_width=True, hide_index=True)

            if comp_an["plot_items"]:
                st.plotly_chart(build_component_error_chart(comp_an["plot_items"]), use_container_width=True)

            if comp_an["has_full_spec"] and comp_an["y_spec"] is not None:
                st.subheader("2. 스펙 대비 총 오차 원인 분해 (소자 오차 vs 외부 계통오차 vs 노이즈)")
                s = comp_an["summary"]
                sc1, sc2, sc3, sc4 = st.columns(4)
                sc1.metric("스펙 대비 총 RMSE", fmt_num(s["rmse_spec"], sig=4))
                sc2.metric("순수 소자 오차 RMS (Δy_comp)", fmt_num(s["rms_comp"], sig=4))
                sc3.metric("외부 계통오차 RMS (Δy_sys)", fmt_num(s["rms_sys"], sig=4))
                sc4.metric("잔여 확률 노이즈 RMSE", fmt_num(s["rmse_final"], sig=4))

                st.plotly_chart(
                    build_spec_decomposition_fig(x_r, y_r, fin_st, comp_an),
                    use_container_width=True,
                )
            else:
                st.info("모든 소자의 스펙값(Nominal)을 입력하면 스펙 이론곡선 대비 오차 3분할 그래프가 함께 표시됩니다.")
        with tab_lab:
            render_lab_report_tab(res)
        # --------------------------------------------------------------
        # Tab 2: 단계별 계통오차 제거 과정
        # --------------------------------------------------------------
        with tab_steps:
            view_mode = st.radio(
                "단계별 보기 방식",
                ["전체 단계 한눈에 보기 (피팅 | 잔차 그리드)", "특정 단계 정밀 해부 (제거 전 → Δf → 제거 후)"],
                horizontal=True,
            )

            if view_mode.startswith("전체 단계"):
                st.plotly_chart(
                    build_all_stages_grid_fig(
                        x_r,
                        y_r,
                        stages,
                        ref_outlier_idx=ref_out_idx,
                        standardized=standardized,
                        zoom_inliers=zoom_inliers,
                        show_smooth=show_smooth,
                        share_res_scale=share_res_scale,
                    ),
                    use_container_width=True,
                )
            else:
                if len(stages) > 1:
                    stage_labels = [s.label for s in stages]
                    chosen_label = st.select_slider(
                        "확인할 제거 단계를 선택하세요",
                        options=stage_labels,
                        value=stage_labels[-1],
                    )
                    chosen_idx = stage_labels.index(chosen_label)
                else:
                    chosen_idx = 0
                    st.info("추가로 채택된 외부 계통오차 항이 없어 Stage 0(초기 이론식)만 표시됩니다.")

                stg_cur = stages[chosen_idx]
                st.markdown(f"**현재 단계 수식:** `{stg_cur.state.expr}`")
                st.plotly_chart(
                    build_stage_inspector_fig(
                        x_r,
                        y_r,
                        stages,
                        stage_idx=chosen_idx,
                        ref_outlier_idx=ref_out_idx,
                        standardized=standardized,
                        zoom_inliers=zoom_inliers,
                        show_smooth=show_smooth,
                    ),
                    use_container_width=True,
                )

            st.subheader("단계별 지표 및 소자 파라미터 변화 추이")
            base_names = [p.name for p in init_st.param_specs]
            inlier_mask = np.ones(x_r.size, dtype=bool)
            inlier_mask[ref_out_idx] = False
            stage_rows = []
            for stg in stages:
                rmse_i = float(np.sqrt(np.mean((y_r[inlier_mask] - stg.state.y_pred[inlier_mask]) ** 2)))
                row_d = {
                    "단계": stg.label,
                    "제거/반영 항목": stg.description,
                    "인라이어 RMSE": fmt_num(rmse_i, sig=4),
                    "Log-Evidence": round(stg.state.log_evidence, 2),
                    "CV ELPD": round(stg.state.cv_elpd, 2),
                    "DW": round(stg.state.diag.durbin_watson, 2),
                    "Lag-1": round(stg.state.diag.lag1_autocorr, 3),
                }
                for b_i, b_name in enumerate(base_names):
                    row_d[b_name] = fmt_num(stg.state.theta[b_i], sig=5)
                stage_rows.append(row_d)
            st.dataframe(pd.DataFrame(stage_rows), use_container_width=True, hide_index=True)

            if len(fin_st.events) > 0:
                with st.expander("🔧 원하는 계통오차만 골라 직접 재피팅 (개별/조합 제거 테스트)", expanded=False):
                    ev_map = {ev.tag: ev for ev in fin_st.events}
                    sel_tags = st.multiselect(
                        "모델에 포함(=잔차에서 제거)할 항을 선택하세요",
                        options=list(ev_map.keys()),
                        default=[fin_st.events[0].tag],
                        format_func=lambda t: f"{t} — {describe_event_tag(t)}",
                    )
                    sel_het = st.checkbox("이분산 노이즈 모델 σ(x)도 함께 적용", value=False, key="custom_subset_het")
                    if st.button("선택한 조합으로 재피팅 실행", key="btn_custom_subset"):
                        with st.spinner("선택한 조합으로 재피팅 중..."):
                            disc: SymbolicPhysicsDiscoverer = res["discoverer"]
                            sub_st = disc.refit_subset(
                                x_r,
                                y_r,
                                res["base_expr_free"],
                                res["base_params"],
                                [ev_map[t] for t in sel_tags],
                                heteroscedastic=sel_het,
                                run_cv=True,
                            )
                            st.session_state["custom_subset_result"] = {
                                "tags": list(sel_tags),
                                "het": sel_het,
                                "state": sub_st,
                            }

                    if "custom_subset_result" in st.session_state:
                        csr = st.session_state["custom_subset_result"]
                        sub_st: FittedState = csr["state"]
                        tag_str = ", ".join(csr["tags"]) if csr["tags"] else "없음 (초기 이론식)"
                        if csr["het"]:
                            tag_str += " + 이분산 σ(x)"
                        st.caption(f"적용 조합: **{tag_str}** | `LogEvid={sub_st.log_evidence:.2f}`, `CV_ELPD={sub_st.cv_elpd:.2f}`")
                        sub_stage = DiscoveryStage(
                            step_idx=1,
                            label="선택 조합 재피팅",
                            added_tag=None,
                            description=tag_str,
                            state=sub_st,
                        )
                        st.plotly_chart(
                            build_all_stages_grid_fig(
                                x_r,
                                y_r,
                                [stages[0], sub_stage],
                                ref_outlier_idx=ref_out_idx,
                                standardized=standardized,
                                zoom_inliers=zoom_inliers,
                                show_smooth=show_smooth,
                                share_res_scale=share_res_scale,
                            ),
                            use_container_width=True,
                        )

        # --------------------------------------------------------------
        # Tab 3: 초기 vs 최종 비교
        # --------------------------------------------------------------
        with tab_plot:
            st.plotly_chart(
                build_init_vs_final_fig(
                    x_r,
                    y_r,
                    init_st,
                    fin_st,
                    standardized=standardized,
                    zoom_inliers=zoom_inliers,
                    show_smooth=show_smooth,
                    share_res_scale=share_res_scale,
                ),
                use_container_width=True,
            )

        # --------------------------------------------------------------
        # Tab 4: 파라미터 편향 복원 & 상관
        # --------------------------------------------------------------
        with tab_param:
            n_base = len(init_st.param_specs)
            param_rows = []
            for i, p in enumerate(fin_st.param_specs):
                param_rows.append(
                    {
                        "Param": p.name,
                        "Origin": p.origin,
                        "Nominal Spec": fmt_num(p.nominal) if p.nominal is not None else "-",
                        "Initial (Biased)": fmt_num(init_st.theta[i], sig=5) if i < n_base else "(hidden)",
                        "Final (Debiased)": fmt_num(fin_st.theta[i], sig=5),
                        "Std (±)": fmt_num(fin_st.theta_std[i], sig=3),
                        "VIF": round(float(fin_st.vif[i]), 2),
                    }
                )
            st.dataframe(pd.DataFrame(param_rows), use_container_width=True, hide_index=True)
            if len(fin_st.param_specs) > 0:
                st.plotly_chart(build_corr_heatmap(fin_st), use_container_width=True)
            else:
                st.info("자유 파라미터가 없어 상관행렬을 표시하지 않습니다.")

        # --------------------------------------------------------------
        # Tab 5: 계통오차·이상치 분해
        # --------------------------------------------------------------
        with tab_budget:
            inlier = np.ones(x_r.size, dtype=bool)
            inlier[ref_out_idx] = False
            yi = y_r[inlier]
            var_tot = max(float(np.var(yi)), 1e-30)
            mse_init = float(np.mean((yi - init_st.y_pred[inlier]) ** 2))
            mse_fin = float(np.mean((yi - fin_st.y_pred[inlier]) ** 2))
            base_exp = max(0.0, var_tot - mse_init)
            sys_exp = max(0.0, mse_init - mse_fin)

            b_df = pd.DataFrame(
                [
                    {"항목": "초기 이론식 설명 분산", "분산값": fmt_num(base_exp), "비율 (%)": round(100.0 * base_exp / var_tot, 2)},
                    {"항목": "숨겨진 외부 계통오차 설명 분산", "분산값": fmt_num(sys_exp), "비율 (%)": round(100.0 * sys_exp / var_tot, 2)},
                    {"항목": "잔여 순수 확률 노이즈 MSE", "분산값": fmt_num(mse_fin), "비율 (%)": round(100.0 * mse_fin / var_tot, 2)},
                ]
            )
            st.dataframe(b_df, use_container_width=True, hide_index=True)

            if fin_st.heteroscedastic:
                s0 = float(np.exp(fin_st.noise_params[0]))
                ex, ey = fin_st.noise_params[1], fin_st.noise_params[2]
                st.success(
                    f"**이분산 노이즈 채택:** $\\sigma(x) = {fmt_num(s0)} \\cdot \\exp({ex:+.3f}\\tilde{{x}} {ey:+.3f}|\\tilde{{y}}|)$"
                )
            else:
                st.info(f"**동분산 노이즈 유지:** $\\sigma = {fmt_num(float(np.exp(fin_st.noise_params[0])))} $")

            st.markdown(f"**탐지된 이상치 / 글리치 ({len(ref_out_idx)}개)**")
            if len(ref_out_idx) > 0:
                out_rows = [
                    {
                        "index": int(idx),
                        "x": fmt_num(x_r[idx]),
                        "y_obs": fmt_num(y_r[idx]),
                        "y_pred": fmt_num(fin_st.y_pred[idx]),
                        "residual": fmt_num(y_r[idx] - fin_st.y_pred[idx], signed=True),
                        "Student-t 가중치": round(float(fin_st.weights[idx]), 4),
                    }
                    for idx in ref_out_idx
                ]
                st.dataframe(pd.DataFrame(out_rows), use_container_width=True, hide_index=True)
            else:
                st.write("탐지된 이상치가 없습니다.")

        # --------------------------------------------------------------
        # Tab 6: 전체 리포트 & 다운로드
        # --------------------------------------------------------------
        with tab_report:
            st.markdown("**탐색 히스토리**")
            st.code("\n".join(res["history"]), language="text")
            st.markdown("**전체 리포트 전문**")
            st.code(res["report_txt"], language="text")

            out_cols = {
                "x": x_r,
                "y_obs": y_r,
                "y_init_pred": init_st.y_pred,
                "y_debiased_base": comp_an["y_debiased_base"],
                "y_final_pred": fin_st.y_pred,
                "resid_init": y_r - init_st.y_pred,
                "resid_final": y_r - fin_st.y_pred,
                "sigma_est": fin_st.sigma_vec,
                "student_t_weight": fin_st.weights,
                "is_outlier": np.isin(np.arange(x_r.size), ref_out_idx),
            }
            if comp_an["y_spec"] is not None:
                out_cols["y_spec_theory"] = comp_an["y_spec"]
                out_cols["delta_comp_error"] = comp_an["y_debiased_base"] - comp_an["y_spec"]
                out_cols["delta_sys_error"] = fin_st.y_pred - comp_an["y_debiased_base"]
            for stg in stages:
                out_cols[f"y_pred_stage{stg.step_idx}"] = stg.state.y_pred
                out_cols[f"resid_stage{stg.step_idx}"] = y_r - stg.state.y_pred
            out_csv_df = pd.DataFrame(out_cols)

            dl1, dl2, dl3 = st.columns(3)
            dl1.download_button(
                "📄 텍스트 리포트 (.txt)",
                data=res["report_txt"].encode("utf-8"),
                file_name="component_error_report.txt",
                mime="text/plain",
                use_container_width=True,
            )
            dl2.download_button(
                "🔧 소자 오차 분석표 (.csv)",
                data=pd.DataFrame(comp_an["rows"]).to_csv(index=False).encode("utf-8-sig"),
                file_name="component_error_summary.csv",
                mime="text/csv",
                use_container_width=True,
            )
            dl3.download_button(
                "📊 곡선·잔차 전체 데이터 (.csv)",
                data=out_csv_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="symbolic_discovery_results.csv",
                mime="text/csv",
                use_container_width=True,
            )


if __name__ == "__main__":
    main()
