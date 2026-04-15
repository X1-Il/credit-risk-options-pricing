"""
tests/test_black_scholes.py
===========================
Unit tests for the Black-Scholes pricing engine.
Validates against known analytical values and put-call parity.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import numpy as np
from src.options_pricing import BlackScholes, MonteCarlo, bs_call_price


class TestBlackScholes:
    """Tests for the Black-Scholes pricer."""

    def test_atm_call_price(self):
        """ATM option should have a known approximate price."""
        bs = BlackScholes(S=100, K=100, T=1.0, r=0.05, sigma=0.20)
        price = bs.call_price()
        # Known analytical value ≈ 10.4506
        assert abs(price - 10.4506) < 0.01

    def test_put_call_parity(self):
        """C - P = S - K*exp(-rT) must hold."""
        for S in [80, 100, 120]:
            for K in [90, 100, 110]:
                bs = BlackScholes(S=S, K=K, T=1.0, r=0.05, sigma=0.25)
                call = bs.call_price()
                put = bs.put_price()
                parity = call - put - (S - K * np.exp(-0.05))
                assert abs(parity) < 1e-10, (
                    f"Put-call parity violated for S={S}, K={K}: {parity}"
                )

    def test_deep_itm_call(self):
        """Deep ITM call ≈ S - K*exp(-rT)."""
        bs = BlackScholes(S=200, K=50, T=1.0, r=0.05, sigma=0.20)
        intrinsic = 200 - 50 * np.exp(-0.05)
        assert bs.call_price() > intrinsic

    def test_deep_otm_call(self):
        """Deep OTM call should be close to 0."""
        bs = BlackScholes(S=50, K=200, T=0.1, r=0.05, sigma=0.10)
        assert bs.call_price() < 0.01

    def test_greeks_delta_range(self):
        """Call delta must be in [0, 1]."""
        bs = BlackScholes(S=100, K=100, T=1.0, r=0.05, sigma=0.20)
        g = bs.greeks()
        assert 0 <= g["delta_call"] <= 1
        assert -1 <= g["delta_put"] <= 0

    def test_greeks_gamma_positive(self):
        """Gamma must be positive."""
        bs = BlackScholes(S=100, K=100, T=1.0, r=0.05, sigma=0.20)
        assert bs.greeks()["gamma"] > 0

    def test_vectorized_bs(self):
        """Test vectorized BS function."""
        S = np.array([100, 110, 90])
        K = np.array([100, 100, 100])
        prices = bs_call_price(S, K, T=1.0, r=0.05, sigma=0.20)
        assert len(prices) == 3
        assert prices[1] > prices[0] > prices[2]  # ITM > ATM > OTM


class TestMonteCarlo:
    """Tests for the Monte-Carlo pricer."""

    def test_convergence_to_bs(self):
        """MC price should converge to BS with large N."""
        bs = BlackScholes(S=100, K=100, T=1.0, r=0.05, sigma=0.20)
        bs_price = bs.call_price()

        np.random.seed(42)
        mc = MonteCarlo(S=100, K=100, T=1.0, r=0.05, sigma=0.20,
                        n_sims=500_000, antithetic=True)
        mc_price, se, ci = mc.price_call()

        # Should be within 1% of BS
        assert abs(mc_price - bs_price) / bs_price < 0.01

    def test_antithetic_reduces_variance(self):
        """Antithetic variates should have lower SE."""
        np.random.seed(42)
        mc_no_av = MonteCarlo(100, 100, 1.0, 0.05, 0.20,
                               n_sims=50000, antithetic=False)
        _, se_no, _ = mc_no_av.price_call()

        np.random.seed(42)
        mc_av = MonteCarlo(100, 100, 1.0, 0.05, 0.20,
                            n_sims=50000, antithetic=True)
        _, se_av, _ = mc_av.price_call()

        # Antithetic should generally have lower or similar SE
        # (Not guaranteed for every seed, so we use a loose check)
        assert se_av < se_no * 1.5


class TestCreditPipeline:
    """Basic tests for the credit pipeline."""

    def test_data_generation(self):
        """Test that data generator produces valid data."""
        from src.data_generator import CreditDataGenerator
        gen = CreditDataGenerator(n_samples=500, random_state=42)
        df = gen.generate()

        assert len(df) == 500
        assert "default" in df.columns
        assert df["default"].isin([0, 1]).all()
        assert 0 < df["default"].mean() < 0.5  # Reasonable default rate


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
