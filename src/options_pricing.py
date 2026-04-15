"""
src/options_pricing.py
======================
European options pricing engine.

Implements three pricing methods:
  1. Black-Scholes   — Analytical closed-form (benchmark)
  2. Monte-Carlo     — GBM simulation with variance reduction
  3. Neural Network  — MLP trained on BS prices (deep learning proxy)

Also computes option Greeks via finite differences:
  Delta, Gamma, Vega, Theta, Rho

Usage:
    from src.options_pricing import BlackScholes, MonteCarlo, NeuralNetworkPricer
    bs = BlackScholes(S=100, K=100, T=1.0, r=0.05, sigma=0.20)
    print(bs.call_price(), bs.greeks())

    mc = MonteCarlo(S=100, K=100, T=1.0, r=0.05, sigma=0.20, n_sims=200000)
    print(mc.price_call())

    pricer = NeuralNetworkPricer(config)
    pricer.generate_training_data(50000)
    pricer.train()
    pricer.evaluate()
"""

import time
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from typing import Dict, Tuple, Optional


# =============================================================================
# 1. BLACK-SCHOLES ENGINE
# =============================================================================

class BlackScholes:
    """
    Black-Scholes pricing model for European options.

    Assumptions:
      - Constant volatility σ
      - No dividends
      - Risk-free rate r is constant
      - Continuous trading
      - Log-normal stock price distribution

    Parameters
    ----------
    S : float     — Current stock price
    K : float     — Strike price
    T : float     — Time to maturity (years)
    r : float     — Risk-free rate (annualized)
    sigma : float — Volatility (annualized)
    """

    def __init__(self, S: float, K: float, T: float,
                 r: float, sigma: float):
        self.S = S
        self.K = K
        self.T = T
        self.r = r
        self.sigma = sigma

        # Pre-compute d1, d2
        self._d1 = self._compute_d1()
        self._d2 = self._d1 - sigma * np.sqrt(T)

    def _compute_d1(self) -> float:
        """Compute d1 = [ln(S/K) + (r + σ²/2)T] / (σ√T)"""
        numerator = (np.log(self.S / self.K)
                     + (self.r + 0.5 * self.sigma**2) * self.T)
        denominator = self.sigma * np.sqrt(self.T)
        return numerator / denominator

    def call_price(self) -> float:
        """C = S·N(d1) - K·e^(-rT)·N(d2)"""
        return (self.S * norm.cdf(self._d1)
                - self.K * np.exp(-self.r * self.T) * norm.cdf(self._d2))

    def put_price(self) -> float:
        """P = K·e^(-rT)·N(-d2) - S·N(-d1)   [put-call parity]"""
        return (self.K * np.exp(-self.r * self.T) * norm.cdf(-self._d2)
                - self.S * norm.cdf(-self._d1))

    def greeks(self) -> Dict[str, float]:
        """
        Compute option Greeks (analytical formulas).

        Returns dict with: delta_call, delta_put, gamma, vega, theta_call,
        theta_put, rho_call, rho_put
        """
        S, K, T, r, sigma = self.S, self.K, self.T, self.r, self.sigma
        d1, d2 = self._d1, self._d2
        sqrt_T = np.sqrt(T)

        # Delta: ∂C/∂S
        delta_call = norm.cdf(d1)
        delta_put = delta_call - 1.0

        # Gamma: ∂²C/∂S²  (same for call and put)
        gamma = norm.pdf(d1) / (S * sigma * sqrt_T)

        # Vega: ∂C/∂σ  (same for call and put, per 1% move)
        vega = S * sqrt_T * norm.pdf(d1) / 100.0

        # Theta: ∂C/∂t  (per calendar day)
        theta_common = -(S * norm.pdf(d1) * sigma) / (2 * sqrt_T)
        theta_call = (theta_common
                      - r * K * np.exp(-r * T) * norm.cdf(d2)) / 365.0
        theta_put = (theta_common
                     + r * K * np.exp(-r * T) * norm.cdf(-d2)) / 365.0

        # Rho: ∂C/∂r  (per 1% move)
        rho_call = K * T * np.exp(-r * T) * norm.cdf(d2) / 100.0
        rho_put = -K * T * np.exp(-r * T) * norm.cdf(-d2) / 100.0

        return {
            "delta_call": round(delta_call, 6),
            "delta_put":  round(delta_put, 6),
            "gamma":      round(gamma, 6),
            "vega":       round(vega, 6),
            "theta_call": round(theta_call, 6),
            "theta_put":  round(theta_put, 6),
            "rho_call":   round(rho_call, 6),
            "rho_put":    round(rho_put, 6),
        }


def bs_call_price(S, K, T, r, sigma):
    """Vectorized Black-Scholes call price for arrays."""
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


# =============================================================================
# 2. MONTE-CARLO ENGINE
# =============================================================================

class MonteCarlo:
    """
    Monte-Carlo option pricing via Geometric Brownian Motion (GBM).

    Supports:
      - Standard simulation
      - Antithetic variates (variance reduction)
      - Confidence intervals

    The stock price evolves as:
      dS = r·S·dt + σ·S·dW
    Terminal price:
      S_T = S₀·exp((r - σ²/2)T + σ√T·Z),  Z ~ N(0,1)

    Parameters
    ----------
    S, K, T, r, sigma : float — Standard option parameters
    n_sims : int              — Number of simulation paths
    antithetic : bool         — Use antithetic variates for variance reduction
    """

    def __init__(self, S: float, K: float, T: float, r: float, sigma: float,
                 n_sims: int = 200_000, antithetic: bool = True):
        self.S = S
        self.K = K
        self.T = T
        self.r = r
        self.sigma = sigma
        self.n_sims = n_sims
        self.antithetic = antithetic

    def _simulate_terminal_prices(self) -> np.ndarray:
        """
        Simulate terminal stock prices under risk-neutral measure.

        If antithetic=True, generates n_sims/2 normal draws and mirrors
        them, producing n_sims total paths with reduced variance.
        """
        if self.antithetic:
            n_half = self.n_sims // 2
            Z = np.random.standard_normal(n_half)
            Z = np.concatenate([Z, -Z])  # Antithetic pairs
        else:
            Z = np.random.standard_normal(self.n_sims)

        drift = (self.r - 0.5 * self.sigma**2) * self.T
        diffusion = self.sigma * np.sqrt(self.T) * Z
        S_T = self.S * np.exp(drift + diffusion)

        return S_T

    def price_call(self) -> Tuple[float, float, Tuple[float, float]]:
        """
        Price European call option.

        Returns: (price, std_error, (ci_lower, ci_upper))
        """
        S_T = self._simulate_terminal_prices()
        payoffs = np.maximum(S_T - self.K, 0)
        discounted = np.exp(-self.r * self.T) * payoffs

        price = discounted.mean()
        std_error = discounted.std() / np.sqrt(self.n_sims)
        ci = (price - 1.96 * std_error, price + 1.96 * std_error)

        return price, std_error, ci

    def price_put(self) -> Tuple[float, float, Tuple[float, float]]:
        """Price European put option."""
        S_T = self._simulate_terminal_prices()
        payoffs = np.maximum(self.K - S_T, 0)
        discounted = np.exp(-self.r * self.T) * payoffs

        price = discounted.mean()
        std_error = discounted.std() / np.sqrt(self.n_sims)
        ci = (price - 1.96 * std_error, price + 1.96 * std_error)

        return price, std_error, ci

    def convergence_analysis(self, sim_counts: list = None) -> pd.DataFrame:
        """
        Analyze MC convergence by pricing at different simulation counts.

        Returns DataFrame with columns: n_sims, price, std_error, error_vs_bs
        """
        if sim_counts is None:
            sim_counts = [1000, 5000, 10000, 50000, 100000, 200000, 500000]

        bs_price = BlackScholes(
            self.S, self.K, self.T, self.r, self.sigma
        ).call_price()

        rows = []
        for n in sim_counts:
            mc_temp = MonteCarlo(
                self.S, self.K, self.T, self.r, self.sigma,
                n_sims=n, antithetic=self.antithetic
            )
            price, se, ci = mc_temp.price_call()
            rows.append({
                "n_sims": n,
                "mc_price": price,
                "std_error": se,
                "bs_price": bs_price,
                "abs_error": abs(price - bs_price),
                "pct_error": abs(price - bs_price) / bs_price * 100,
            })

        return pd.DataFrame(rows)


# =============================================================================
# 3. NEURAL NETWORK PRICER
# =============================================================================

class NeuralNetworkPricer:
    """
    Feed-forward neural network trained to approximate Black-Scholes pricing.

    The network learns the mapping:
      (S, K, T, r, σ) → Call Price

    This demonstrates that a deep learning model can replicate closed-form
    solutions and potentially learn complex pricing surfaces from data.

    Parameters
    ----------
    config : dict
        Configuration from configs/config.yaml → options.neural_network_pricer
    """

    def __init__(self, config: dict):
        cfg = config.get("options", {}).get("neural_network_pricer", {})
        self.n_train = cfg.get("n_train", 50000)
        self.n_test = cfg.get("n_test", 10000)
        self.hidden_layers = tuple(cfg.get("hidden_layers", [256, 128, 64, 32]))
        self.activation = cfg.get("activation", "relu")
        self.max_iter = cfg.get("max_iter", 1000)
        self.lr_init = cfg.get("learning_rate_init", 0.001)

        self.model: Optional[MLPRegressor] = None
        self.scaler: Optional[StandardScaler] = None
        self.X_train = self.X_test = None
        self.y_train = self.y_test = None
        self.y_pred = None
        self.metrics: dict = {}
        self.train_time: float = 0.0
        self.predict_time: float = 0.0

    def generate_training_data(self, n: Optional[int] = None) -> None:
        """
        Generate random option configurations labeled with BS prices.

        Covers a wide parameter space:
          S     ∈ [40, 200]   — Stock price
          K     ∈ [40, 200]   — Strike price
          T     ∈ [0.05, 3.0] — Maturity
          r     ∈ [0.01, 0.10] — Risk-free rate
          sigma ∈ [0.05, 0.80] — Volatility
        """
        n_train = n or self.n_train
        n_test = self.n_test

        def _make_dataset(size):
            S = np.random.uniform(40, 200, size)
            K = np.random.uniform(40, 200, size)
            T = np.random.uniform(0.05, 3.0, size)
            r = np.random.uniform(0.01, 0.10, size)
            sigma = np.random.uniform(0.05, 0.80, size)

            prices = bs_call_price(S, K, T, r, sigma)
            X = np.column_stack([S, K, T, r, sigma])
            return X, prices

        np.random.seed(42)
        self.X_train, self.y_train = _make_dataset(n_train)
        self.X_test, self.y_test = _make_dataset(n_test)

        print(f"[NN Pricer] Generated {n_train} train + {n_test} test samples")
        print(f"[NN Pricer] Price range: [{self.y_train.min():.2f}, "
              f"{self.y_train.max():.2f}]")

    def train(self) -> None:
        """Train the MLP regressor on generated data."""
        # Standardize inputs
        self.scaler = StandardScaler()
        X_tr = self.scaler.fit_transform(self.X_train)

        # Build and train
        self.model = MLPRegressor(
            hidden_layer_sizes=self.hidden_layers,
            activation=self.activation,
            solver="adam",
            max_iter=self.max_iter,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=42,
            learning_rate_init=self.lr_init,
            batch_size=256,
        )

        t0 = time.time()
        self.model.fit(X_tr, self.y_train)
        self.train_time = time.time() - t0

        print(f"[NN Pricer] Training complete in {self.train_time:.2f}s "
              f"({self.model.n_iter_} epochs)")

    def evaluate(self) -> dict:
        """Evaluate the trained model on the test set."""
        X_te = self.scaler.transform(self.X_test)

        t0 = time.time()
        self.y_pred = self.model.predict(X_te)
        self.predict_time = time.time() - t0

        self.metrics = {
            "mae":  mean_absolute_error(self.y_test, self.y_pred),
            "rmse": np.sqrt(mean_squared_error(self.y_test, self.y_pred)),
            "r2":   r2_score(self.y_test, self.y_pred),
            "mape": np.mean(np.abs(
                (self.y_pred - self.y_test) / np.clip(self.y_test, 1e-8, None)
            )) * 100,
            "max_error": np.max(np.abs(self.y_pred - self.y_test)),
            "train_time": self.train_time,
            "predict_time": self.predict_time,
        }

        print(f"[NN Pricer] MAE={self.metrics['mae']:.4f} | "
              f"RMSE={self.metrics['rmse']:.4f} | "
              f"R²={self.metrics['r2']:.6f} | "
              f"MAPE={self.metrics['mape']:.2f}%")

        return self.metrics

    def predict_single(self, S, K, T, r, sigma) -> float:
        """Price a single option using the trained network."""
        X = np.array([[S, K, T, r, sigma]])
        X_sc = self.scaler.transform(X)
        return self.model.predict(X_sc)[0]

    def predict_batch(self, params_array: np.ndarray) -> np.ndarray:
        """Price a batch of options. params_array shape: (n, 5)."""
        X_sc = self.scaler.transform(params_array)
        return self.model.predict(X_sc)


# =============================================================================
# 4. COMPARISON RUNNER
# =============================================================================

def run_pricing_comparison(nn_pricer: NeuralNetworkPricer) -> pd.DataFrame:
    """
    Compare all three pricing methods across representative scenarios.

    Returns a DataFrame with BS, MC, NN prices and timing for each scenario.
    """
    scenarios = [
        {"S": 100, "K": 100, "T": 1.0,  "r": 0.05, "sigma": 0.20, "label": "ATM, 1Y, σ=20%"},
        {"S": 100, "K": 110, "T": 1.0,  "r": 0.05, "sigma": 0.20, "label": "OTM 10%, 1Y"},
        {"S": 100, "K":  90, "T": 1.0,  "r": 0.05, "sigma": 0.20, "label": "ITM 10%, 1Y"},
        {"S": 100, "K": 100, "T": 0.25, "r": 0.05, "sigma": 0.20, "label": "ATM, 3M"},
        {"S": 100, "K": 100, "T": 1.0,  "r": 0.05, "sigma": 0.40, "label": "ATM, 1Y, σ=40%"},
        {"S": 100, "K": 100, "T": 2.0,  "r": 0.03, "sigma": 0.30, "label": "ATM, 2Y, σ=30%"},
        {"S": 150, "K": 140, "T": 0.5,  "r": 0.04, "sigma": 0.25, "label": "ITM, 6M, S=150"},
        {"S":  80, "K": 100, "T": 1.0,  "r": 0.06, "sigma": 0.35, "label": "Deep OTM"},
        {"S": 120, "K": 100, "T": 0.1,  "r": 0.05, "sigma": 0.15, "label": "Deep ITM, 1M"},
        {"S": 100, "K": 130, "T": 2.0,  "r": 0.02, "sigma": 0.50, "label": "Far OTM, 2Y, σ=50%"},
    ]

    rows = []
    for sc in scenarios:
        S, K, T, r, sigma = sc["S"], sc["K"], sc["T"], sc["r"], sc["sigma"]

        # Black-Scholes
        t0 = time.time()
        bs = BlackScholes(S, K, T, r, sigma)
        bs_price = bs.call_price()
        bs_time = time.time() - t0
        greeks = bs.greeks()

        # Monte-Carlo (200K paths, antithetic)
        t0 = time.time()
        mc = MonteCarlo(S, K, T, r, sigma, n_sims=200_000, antithetic=True)
        mc_price, mc_se, mc_ci = mc.price_call()
        mc_time = time.time() - t0

        # Neural Network
        t0 = time.time()
        nn_price = nn_pricer.predict_single(S, K, T, r, sigma)
        nn_time = time.time() - t0

        rows.append({
            "Scenario": sc["label"],
            "S": S, "K": K, "T": T, "r": r, "σ": sigma,
            "BS Price":     round(bs_price, 4),
            "MC Price":     round(mc_price, 4),
            "MC SE":        round(mc_se, 4),
            "NN Price":     round(nn_price, 4),
            "MC Err (%)":   round(abs(mc_price - bs_price) / max(bs_price, 1e-8) * 100, 4),
            "NN Err (%)":   round(abs(nn_price - bs_price) / max(bs_price, 1e-8) * 100, 4),
            "BS Time (μs)": round(bs_time * 1e6, 1),
            "MC Time (ms)": round(mc_time * 1000, 1),
            "NN Time (μs)": round(nn_time * 1e6, 1),
            "Delta":        greeks["delta_call"],
            "Gamma":        greeks["gamma"],
            "Vega":         greeks["vega"],
        })

    return pd.DataFrame(rows)
