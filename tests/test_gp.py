"""
Tests for Gaussian Process (GP) functionality.

Tests include:
- Base GP initialization and setup
- Fitting hyperparameters
- Adding random points
- Evaluating predictions (mean and variance)
- Random point generation
- State save/load
"""

import numpy as np
import pytest
import jax
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular
import sys
from BOBE.surrogate.clf import SVMClassifier
from BOBE.surrogate.clf_gp import ClassifierGP
from BOBE.surrogate.gp import GP, FantasyCache, fast_update_cholesky, safe_noise_floor
from BOBE.kernels import Kernel, RBFKernel, MaternKernel
from BOBE.surrogate import Surrogate
from BOBE.transforms import PrincipalAxesTransform


def generate_test_data(n_samples=50, d=2, seed=42):
    """Generate synthetic test data for GP."""
    rng = np.random.RandomState(seed)
    X = rng.uniform(0, 1, size=(n_samples, d))
    # Simple function: sum of squares
    y = -np.sum((X - 0.5)**2, axis=1).reshape(-1, 1)
    return X, y


def test_gp_initialization():
    """Test basic GP initialization."""
    print("\n" + "="*80)
    print("TEST: GP Initialization")
    print("="*80)
    
    X, y = generate_test_data(n_samples=20, d=3)
    
    kernel = RBFKernel(
        lengthscale_bounds=[0.01, 10],
        kernel_variance_bounds=[1e-4, 1e4],
    )
    gp = GP(train_x=X, train_y=y, kernel=kernel, noise_std=1e-3)

    assert gp.ndim == 3, f"Expected ndim=3, got {gp.ndim}"
    assert gp.train_x.shape[0] == 20, f"Expected 20 training points, got {gp.train_x.shape[0]}"
    assert isinstance(gp.kernel, RBFKernel)
    assert gp.kernel is kernel
    assert gp.kernel.lengthscale_bounds == [0.01, 10.0]
    assert gp.kernel.kernel_variance_bounds == [1e-4, 1e4]

    print(f"✓ GP initialized with {gp.npoints} points in {gp.ndim}D")
    print(f"✓ Kernel: {type(gp.kernel).__name__}")
    print(f"✓ Initial lengthscales: {gp.kernel.lengthscales}")
    print(f"✓ Initial kernel variance: {gp.kernel.kernel_variance}")
    print(f"✓ Y mean: {gp.y_mean:.4f}, Y std: {gp.y_std:.4f}")
    

def test_gp_fitting():
    """Test GP hyperparameter fitting."""
    print("\n" + "="*80)
    print("TEST: GP Hyperparameter Fitting")
    print("="*80)
    
    X, y = generate_test_data(n_samples=30, d=2)
    
    gp = GP(
        train_x=X,
        train_y=y,
        kernel=MaternKernel(lengthscale_prior="DSLP"),
        optimizer="scipy",
    )
    
    print(f"Initial hyperparameters:")
    print(f"  Lengthscales: {gp.kernel.lengthscales}")
    print(f"  Kernel variance: {gp.kernel.kernel_variance:.4f}")
    
    # Fit the GP
    result = gp.fit(maxiter=200, x0=None)
    
    print(f"\nAfter fitting:")
    print(f"  MLL: {result['mll']:.4f}")
    print(f"  Lengthscales: {gp.kernel.lengthscales}")
    print(f"  Kernel variance: {gp.kernel.kernel_variance:.4f}")
    
    # Check that hyperparameters were updated
    assert result['mll'] is not None, "MLL should not be None after fitting"
    print(f"\n✓ GP fitted successfully with MLL = {result['mll']:.4f}")


def test_gp_predictions():
    """Test GP mean and variance predictions."""
    print("\n" + "="*80)
    print("TEST: GP Predictions")
    print("="*80)
    
    X, y = generate_test_data(n_samples=25, d=2)
    
    gp = GP(train_x=X, train_y=y, kernel=RBFKernel(), noise_std=1e-3)
    
    # Single point prediction
    test_point = jnp.array([0.5, 0.5])
    mean_single = gp.predict_mean(test_point)
    var_single = gp.predict_var(test_point)
    mean_p, var_p = gp.predict(test_point)
    mean_s, var_s = gp.predict(test_point, standardized=True)

    print(f"Single point prediction at [0.5, 0.5]:")
    print(f"  Mean: {mean_single:.4f}")
    print(f"  Variance: {var_single:.4e}")

    assert mean_single.shape == (), f"Expected scalar mean, got shape {mean_single.shape}"
    assert var_single.shape == (), f"Expected scalar variance, got shape {var_single.shape}"
    assert var_single > 0, "Variance must be positive"
    np.testing.assert_allclose(mean_single, mean_p, rtol=1e-12)
    np.testing.assert_allclose(var_single, var_p, rtol=1e-12)
    np.testing.assert_allclose(mean_s * gp.y_std + gp.y_mean, mean_p, rtol=1e-12)
    np.testing.assert_allclose(var_s * gp.y_std**2, var_p, rtol=1e-12)

    # Batched prediction
    test_points = jnp.array([[0.2, 0.3], [0.7, 0.8], [0.5, 0.5]])
    means_batch = gp.predict_mean(test_points)
    vars_batch = gp.predict_var(test_points)
    means_p, vars_p = gp.predict(test_points)

    print(f"\nBatch prediction for {test_points.shape[0]} points:")
    print(f"  Means: {means_batch}")
    print(f"  Variances: {vars_batch}")

    assert means_batch.shape == (3,), f"Expected shape (3,), got {means_batch.shape}"
    assert vars_batch.shape == (3,), f"Expected shape (3,), got {vars_batch.shape}"
    assert jnp.all(vars_batch > 0), "All variances must be positive"
    np.testing.assert_allclose(means_batch, means_p, rtol=1e-12)
    np.testing.assert_allclose(vars_batch, vars_p, rtol=1e-12)
    np.testing.assert_allclose(means_batch[2], mean_single, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(vars_batch[2], var_single, rtol=1e-9, atol=1e-12)

    # Check that prediction at training point has low variance
    train_point = X[0]
    mean_at_train = gp.predict_mean(train_point)
    var_at_train = gp.predict_var(train_point)
    
    print(f"\nPrediction at training point:")
    print(f"  True value: {y[0,0]:.4f}")
    print(f"  Predicted mean: {mean_at_train:.4f}")
    print(f"  Predicted variance: {var_at_train:.4e}")
    
    # Variance at training point should be close to noise level
    assert var_at_train < 1e-3, f"Variance at training point too high: {var_at_train}"
    
    print(f"\n✓ All prediction tests passed")


def test_gp_update():
    """Test adding new points to GP."""
    print("\n" + "="*80)
    print("TEST: GP Update with New Points")
    print("="*80)
    
    X, y = generate_test_data(n_samples=15, d=2)
    
    gp = GP(train_x=X, train_y=y, kernel=RBFKernel())
    initial_size = gp.npoints
    
    print(f"Initial GP size: {initial_size} points")
    
    # Add new points
    new_X = jnp.array([[0.8, 0.2], [0.3, 0.9]])
    new_y = -jnp.sum((new_X - 0.5)**2, axis=1, keepdims=True)
    
    gp.update(new_X, new_y)
    
    print(f"After update: {gp.npoints} points")
    
    assert gp.npoints == initial_size + 2, f"Expected {initial_size + 2} points, got {gp.npoints}"
    
    # Try adding duplicate point
    gp.update(new_X[0:1], new_y[0:1])
    assert gp.npoints == initial_size + 2, "Duplicate point should not be added"
    
    print(f"✓ GP update successful, duplicates correctly handled")


def test_gp_random_point():
    """Test random point generation."""
    print("\n" + "="*80)
    print("TEST: Random Point Generation")
    print("="*80)
    
    X, y = generate_test_data(n_samples=20, d=3)
    gp = GP(train_x=X, train_y=y, kernel=RBFKernel())
    
    # Generate multiple random points
    rng = np.random.default_rng(42)
    points = []
    for i in range(10):
        pt = gp.get_random_point(rng=rng)
        points.append(pt)
        print(f"  Point {i+1}: {pt}")
    
    points = np.array(points)
    
    assert points.shape == (10, 3), f"Expected shape (10, 3), got {points.shape}"
    assert np.all(points >= 0) and np.all(points <= 1), "Points should be in unit cube [0,1]^d"
    
    # Check that points are different (not all the same)
    assert not np.allclose(points, points[0]), "Random points should be different"
    
    print(f"\n✓ Random point generation successful")


def test_gp_state_dict():
    """Test GP state save/load."""
    print("\n" + "="*80)
    print("TEST: GP State Save/Load")
    print("="*80)
    
    X, y = generate_test_data(n_samples=20, d=2)
    
    gp1 = GP(
        train_x=X,
        train_y=y,
        kernel=RBFKernel(
            lengthscales=jnp.array([0.5, 0.3]),
            kernel_variance=2.0,
        ),
        noise_std=1e-3,
    )

    # Get state dict
    state = gp1.state_dict()

    print(f"State dict keys: {list(state.keys())}")

    # Create new GP from state (both via GP and polymorphic Surrogate)
    gp2 = GP.from_state_dict(state)
    gp3 = Surrogate.from_state_dict(state)
    assert isinstance(gp3, GP)
    
    # Check that GPs are identical
    assert gp2.ndim == gp1.ndim, "Dimensions don't match"
    assert gp2.npoints == gp1.npoints, "Number of points don't match"
    assert jnp.allclose(gp2.kernel.lengthscales, gp1.kernel.lengthscales), "Lengthscales don't match"
    assert jnp.isclose(gp2.kernel.kernel_variance, gp1.kernel.kernel_variance), "Kernel variance doesn't match"
    assert jnp.allclose(gp2.train_x, gp1.train_x), "Training X doesn't match"
    
    # Check predictions are the same
    test_point = jnp.array([0.5, 0.5])
    mean1 = gp1.predict_mean(test_point)
    mean2 = gp2.predict_mean(test_point)
    
    print(f"\nPrediction comparison at [0.5, 0.5]:")
    print(f"  Original GP mean: {mean1:.4f}")
    print(f"  Loaded GP mean: {mean2:.4f}")
    print(f"  Difference: {abs(mean1 - mean2):.4e}")
    
    assert jnp.isclose(mean1, mean2, rtol=1e-6), "Predictions don't match"
    
    print(f"\n✓ State save/load successful")


def test_gp_copy():
    """Test GP copy functionality."""
    print("\n" + "="*80)
    print("TEST: GP Copy")
    print("="*80)
    
    X, y = generate_test_data(n_samples=15, d=2)
    
    gp1 = GP(train_x=X, train_y=y, kernel=RBFKernel())
    gp2 = gp1.copy()
    
    # Check that copy is independent
    new_X = jnp.array([[0.9, 0.1]])
    new_y = jnp.array([[-0.5]])
    
    gp2.update(new_X, new_y)
    
    print(f"Original GP size: {gp1.npoints}")
    print(f"Copied GP size: {gp2.npoints}")
    
    assert gp1.npoints != gp2.npoints, "Copy should be independent"
    assert gp2.npoints == gp1.npoints + 1, "Copied GP should have one more point"
    
    print(f"✓ GP copy is independent")


def test_gp_different_kernels():
    """Test GP with different kernel types."""
    print("\n" + "="*80)
    print("TEST: Different Kernel Types")
    print("="*80)
    
    X, y = generate_test_data(n_samples=20, d=2)
    
    # RBF kernel
    gp_rbf = GP(train_x=X, train_y=y, kernel=RBFKernel())
    mean_rbf = gp_rbf.predict_mean(jnp.array([0.5, 0.5]))

    # Matern kernel
    gp_matern = GP(train_x=X, train_y=y, kernel=MaternKernel())
    mean_matern = gp_matern.predict_mean(jnp.array([0.5, 0.5]))
    
    print(f"RBF kernel prediction: {mean_rbf:.4f}")
    print(f"Matern kernel prediction: {mean_matern:.4f}")
    
    # Both should give reasonable predictions (not too different, but not identical)
    assert not jnp.isclose(mean_rbf, mean_matern, rtol=0.01), "Different kernels should give different predictions"
    
    print(f"✓ Both kernel types work correctly")


def test_gp_surrogate_interface():
    """Test GP adheres to the Surrogate ABC and incomplete subclasses fail."""
    X, y = generate_test_data(n_samples=15, d=2)
    gp = GP(train_x=X, train_y=y, kernel=RBFKernel())
    assert isinstance(gp, Surrogate)

    class IncompleteSurrogate(Surrogate):
        pass

    with pytest.raises(TypeError):
        IncompleteSurrogate()


def test_gp_optimizable_noise_and_saas():
    """Test fixed vs optimizable raw noise_std priors, SAAS prior, and state_dict round-trip."""
    rng = np.random.default_rng(7)
    X = rng.uniform(0.0, 1.0, size=(30, 2))
    y = -np.sum((X - 0.5) ** 2, axis=1, keepdims=True) + rng.normal(0.0, 0.05, size=(30, 1))

    gp_fixed = GP(train_x=X, train_y=y, kernel=RBFKernel(), noise_std=1e-3)
    assert gp_fixed.fixed_noise
    assert "noise_std" not in gp_fixed.hyperparam_names
    gp_fixed.fit(maxiter=50)
    assert float(gp_fixed.noise_std) == pytest.approx(1e-3)

    gp = GP(
        train_x=X,
        train_y=y,
        kernel=MaternKernel(),
        noise_std=0.1,
        noise_std_bounds=[1e-3, 1.0],
        noise_std_prior=None,
        param_names=["a", "b"],
    )
    assert not gp.fixed_noise
    assert "noise_std" in gp.hyperparam_names
    assert gp.num_hyperparams == 4
    assert "noise_std" in gp.hyperparams_dict()

    res = gp.fit(maxiter=100)
    assert np.isfinite(res["mll"])
    assert 1e-3 <= float(gp.noise_std) <= 1.0
    np.testing.assert_allclose(gp.get_hyperparams(), jnp.exp(res["params"]), rtol=1e-10)

    restored = GP.from_state_dict(gp.state_dict())
    assert not restored.fixed_noise
    assert restored.noise_std_bounds == [1e-3, 1.0]
    assert restored.param_names == ["a", "b"]
    np.testing.assert_allclose(float(restored.noise_std), float(gp.noise_std), rtol=1e-12)
    pt = jnp.array([0.4, 0.6])
    np.testing.assert_allclose(restored.predict_mean(pt), gp.predict_mean(pt), rtol=1e-10)

    gp_saas = GP(
        train_x=X,
        train_y=y,
        kernel=RBFKernel(lengthscale_prior="SAAS"),
        noise_std=0.05,
        noise_std_bounds=[1e-3, 1.0],
        noise_std_prior={"name": "LogNormal", "loc": -3.0, "scale": 1.0},
    )
    assert gp_saas.hyperparam_names == ["lengthscales", "kernel_variance", "tausq", "noise_std"]
    assert gp_saas.num_hyperparams == 5
    res_saas = gp_saas.fit(maxiter=50)
    assert np.isfinite(res_saas["mll"])


def test_gp_custom_kernel_and_validation():
    """Test passing a Kernel instance directly and rejecting non-Kernel arguments."""
    X, y = generate_test_data(n_samples=20, d=2)
    custom = RBFKernel(lengthscales=jnp.array([0.4, 0.6]), kernel_variance=2.0)
    gp = GP(train_x=X, train_y=y, kernel=custom)
    assert gp.kernel is custom
    assert np.isfinite(float(gp.predict_mean(jnp.array([0.5, 0.5]))))

    with pytest.raises(TypeError):
        GP(train_x=X, train_y=y)

    with pytest.raises(TypeError, match="Kernel instance"):
        GP(train_x=X, train_y=y, kernel="rbf")

    wrong_dim_kernel = RBFKernel(lengthscales=jnp.array([0.4, 0.6, 0.8]))
    with pytest.raises(ValueError, match="ndim=3"):
        GP(train_x=X, train_y=y, kernel=wrong_dim_kernel)


def test_gp_deferred_initialization_and_nan_filtering():
    """Test deferred GP & Kernel initialization (train_x=None) and NaN filtering in update()."""
    X, y = generate_test_data(n_samples=15, d=3)
    kernel = MaternKernel(lengthscale_prior="DSLP")
    assert kernel.ndim is None
    assert kernel.lengthscales is None

    gp = GP(kernel=kernel)
    assert gp.ndim is None
    assert gp.npoints == 0

    gp.update(X, y.flatten())
    assert gp.ndim == 3
    assert kernel.ndim == 3
    assert kernel.lengthscales.shape == (3,)
    assert gp.npoints == 15
    assert np.isfinite(float(gp.predict_mean(jnp.array([0.5, 0.5, 0.5]))))

    new_x = jnp.array([[np.nan, 0.5, 0.5], [0.11, 0.22, 0.33], [0.44, 0.55, 0.66]])
    new_y = jnp.array([[-1.0], [np.nan], [-0.5]])
    gp.update(new_x, new_y)
    assert gp.npoints == 16


def test_gp_save_load_polymorphic(tmp_path):
    """Test saving a GP and loading via both GP.load and Surrogate.load."""
    X, y = generate_test_data(n_samples=15, d=2)
    kernel = MaternKernel(
        lengthscales=jnp.array([0.3, 0.7]),
        kernel_variance=1.5,
        lengthscale_prior="DSLP",
    )
    gp = GP(
        train_x=X,
        train_y=y,
        kernel=kernel,
        noise_std=0.05,
        noise_std_prior=None,
        noise_std_bounds=[1e-3, 1.0],
        param_names=["p0", "p1"],
    )
    path = tmp_path / "test_gp"
    gp.save(str(path))

    loaded_gp = GP.load(str(path))
    loaded_poly = Surrogate.load(str(path))
    assert isinstance(loaded_poly, GP)
    assert isinstance(loaded_poly.kernel, MaternKernel)
    pt = jnp.array([0.4, 0.6])
    np.testing.assert_allclose(loaded_gp.predict_mean(pt), gp.predict_mean(pt), rtol=1e-12)
    np.testing.assert_allclose(loaded_poly.predict_mean(pt), gp.predict_mean(pt), rtol=1e-12)
    np.testing.assert_allclose(float(loaded_poly.noise_std), 0.05, rtol=1e-12)
    assert not loaded_poly.fixed_noise


def test_gp_fantasy_var():
    """Test precompute_fantasy_cache and fantasy_var."""
    X, y = generate_test_data(n_samples=20, d=2)
    gp = GP(train_x=X, train_y=y, kernel=RBFKernel(), noise_std=0.02)
    rng = np.random.default_rng(123)
    mc_points = jnp.array(rng.uniform(0.0, 1.0, size=(32, 2)))
    new_x = jnp.array([0.5, 0.5])

    cache = gp.precompute_fantasy_cache(mc_points)
    fvar_lat = gp.fantasy_var(new_x, mc_points, cache)
    assert fvar_lat.shape == (32,)
    assert jnp.all(fvar_lat > 0)
    assert jnp.all(fvar_lat <= gp.predict_var(mc_points) + 1e-10)
    fvar_noisy = gp.fantasy_var(new_x, mc_points, cache, include_noise=True)
    np.testing.assert_allclose(
        np.asarray(fvar_noisy - fvar_lat), 0.02 ** 2, rtol=1e-10, atol=1e-12
    )


_ROTATION_COVARIANCE = np.array([[0.09, 0.06], [0.06, 0.16]])


def _reference_fantasy_var(gp, new_x, mc_points, *, include_noise=False):
    """Previous O(N^2 M) implementation of ``GP.fantasy_var``."""
    new_x = jnp.atleast_2d(new_x)
    k = gp.kernel.covariance(gp.train_x, new_x).flatten()
    k_self = gp.kernel.diagonal(new_x)[0] + gp._total_noise_var_std()
    L_new = fast_update_cholesky(gp.cholesky, k, k_self)
    k12 = jnp.vstack([
        gp.kernel.covariance(gp.train_x, mc_points),
        gp.kernel.covariance(new_x, mc_points),
    ])
    vv = solve_triangular(L_new, k12, lower=True)
    k22 = gp.kernel.diagonal(mc_points)
    if include_noise:
        k22 = k22 + gp._obs_noise_var_std()
    var = k22 - jnp.sum(vv * vv, axis=0)
    return jnp.clip(var, safe_noise_floor, None) * gp.y_std**2


def _make_fantasy_gp(
    n=40,
    d=3,
    seed=0,
    kernel_cls=RBFKernel,
    noise_std=0.0,
    lengthscale=0.3,
    input_transform=None,
    classifier=None,
    **gp_kwargs,
):
    rng = np.random.default_rng(seed)
    x = rng.uniform(size=(n, d))
    y = -np.sum((x - 0.5) ** 2, axis=1) / 0.05
    kernel = kernel_cls(
        lengthscales=jnp.full(d, lengthscale),
        input_transform=input_transform,
    )
    if classifier is not None:
        return ClassifierGP(
            kernel=kernel,
            classifier=classifier,
            train_x=jnp.asarray(x),
            train_y=jnp.asarray(y),
            noise_std=noise_std,
            **gp_kwargs,
        )
    return GP(
        kernel=kernel,
        train_x=jnp.asarray(x),
        train_y=jnp.asarray(y),
        noise_std=noise_std,
        **gp_kwargs,
    )


def _make_mc_points(m=32, d=3, seed=1):
    rng = np.random.default_rng(seed)
    return jnp.asarray(np.clip(0.5 + 0.15 * rng.normal(size=(m, d)), 0.0, 1.0))


def _make_rotated_gp():
    transform = PrincipalAxesTransform(
        covariance=_ROTATION_COVARIANCE,
        rotation_dims=[0, 2],
        param_bounds=np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]),
    )
    return _make_fantasy_gp(input_transform=transform)


_FANTASY_GP_VARIANTS = {
    "rbf": lambda: _make_fantasy_gp(),
    "matern": lambda: _make_fantasy_gp(kernel_cls=MaternKernel),
    "rotated": _make_rotated_gp,
    "classifier": lambda: _make_fantasy_gp(classifier=SVMClassifier(), clf_use_size=1000),
}


@pytest.mark.parametrize("variant", sorted(_FANTASY_GP_VARIANTS))
def test_fantasy_var_matches_reference(variant):
    """Schur-complement fantasy_var matches the reference O(N^2 M) solve."""
    gp = _FANTASY_GP_VARIANTS[variant]()
    mc_points = _make_mc_points()
    cache = gp.precompute_fantasy_cache(mc_points)
    assert isinstance(cache, FantasyCache)

    rng = np.random.default_rng(2)
    candidates = list(rng.uniform(size=(5, 3))) + [np.asarray(mc_points[3])]
    for x in candidates:
        schur = gp.fantasy_var(x, mc_points, cache)
        ref = _reference_fantasy_var(gp, x, mc_points)
        np.testing.assert_allclose(np.asarray(schur), np.asarray(ref), rtol=1e-9, atol=1e-14)


def test_fantasy_var_grad_matches_reference():
    """Autodiff gradient of Schur fantasy_var (var and std) matches the reference solve."""
    gp = _make_fantasy_gp()
    mc_points = _make_mc_points()
    cache = gp.precompute_fantasy_cache(mc_points)
    x = jnp.array([0.3, 0.6, 0.45])

    for reducer in (jnp.mean, lambda v: jnp.mean(jnp.sqrt(v))):
        val, grad = jax.value_and_grad(lambda z: reducer(gp.fantasy_var(z, mc_points, cache)))(x)
        ref_val, ref_grad = jax.value_and_grad(lambda z: reducer(_reference_fantasy_var(gp, z, mc_points)))(x)
        np.testing.assert_allclose(float(val), float(ref_val), rtol=1e-10)
        np.testing.assert_allclose(np.asarray(grad), np.asarray(ref_grad), rtol=1e-7, atol=1e-12)


@pytest.mark.parametrize("include_noise", [True, False])
def test_fantasy_var_scan_rows_match_per_candidate(include_noise):
    """Each row j of fantasy_var_scan equals fantasy_var at mc_points[j]."""
    gp = _make_fantasy_gp(noise_std=0.2)
    mc_points = _make_mc_points()
    cache = gp.precompute_fantasy_cache(mc_points)
    scan = gp.fantasy_var_scan(mc_points, cache, include_noise=include_noise)
    assert scan.shape == (len(mc_points), len(mc_points))
    for j in range(len(mc_points)):
        expected = gp.fantasy_var(mc_points[j], mc_points, cache, include_noise=include_noise)
        ref = _reference_fantasy_var(gp, mc_points[j], mc_points, include_noise=include_noise)
        np.testing.assert_allclose(np.asarray(scan[j]), np.asarray(expected), rtol=1e-9, atol=1e-14)
        np.testing.assert_allclose(np.asarray(scan[j]), np.asarray(ref), rtol=1e-9, atol=1e-14)


def test_surrogate_default_fantasy_var_scan_matches_gp():
    """Default Surrogate.fantasy_var_scan matches GP's O(M^2) scan."""
    gp = _make_fantasy_gp(n=20, d=3)
    mc_points = _make_mc_points(m=12, d=3)
    cache = gp.precompute_fantasy_cache(mc_points)

    fast_scan = gp.fantasy_var_scan(mc_points, cache)
    default_scan = Surrogate.fantasy_var_scan(gp, mc_points, cache)
    np.testing.assert_allclose(np.asarray(default_scan), np.asarray(fast_scan), rtol=1e-9, atol=1e-14)


def test_conditioned_cache_shared_matches_updated_gp():
    """In-place conditioning equals precomputing on a GP updated with the point."""
    gp = _make_fantasy_gp()
    mc_points = _make_mc_points()
    x_new = jnp.array([0.42, 0.55, 0.61])

    conditioned = gp.condition_fantasy_cache(
        gp.precompute_fantasy_cache(mc_points), x_new, mc_points
    )

    updated = GP.from_state_dict(gp.state_dict())
    updated.update(x_new, updated.predict_mean(x_new))
    expected = updated.precompute_fantasy_cache(mc_points)

    for name in FantasyCache._fields:
        np.testing.assert_allclose(
            np.asarray(getattr(conditioned, name)),
            np.asarray(getattr(expected, name)),
            rtol=1e-8,
            atol=1e-10,
            err_msg=name,
        )


def test_conditioned_cache_fresh_mc_points_matches_updated_gp():
    """Conditioning directly onto new MC points equals a fresh cache on the updated GP."""
    gp = _make_fantasy_gp()
    mc_points = _make_mc_points(seed=1)
    new_mc_points = _make_mc_points(m=20, seed=5)
    x_new = jnp.array([0.42, 0.55, 0.61])

    cache = gp.precompute_fantasy_cache(mc_points)
    conditioned = gp.condition_fantasy_cache(cache, x_new, new_mc_points=new_mc_points)

    updated = GP.from_state_dict(gp.state_dict())
    updated.update(x_new, updated.predict_mean(x_new))
    expected = updated.precompute_fantasy_cache(new_mc_points)

    for name in FantasyCache._fields:
        np.testing.assert_allclose(
            np.asarray(getattr(conditioned, name)),
            np.asarray(getattr(expected, name)),
            rtol=1e-8,
            atol=1e-10,
            err_msg=name,
        )


def test_condition_fantasy_cache_requires_mc_points():
    gp = _make_fantasy_gp(n=10, d=2)
    mc_points = _make_mc_points(m=8, d=2)
    cache = gp.precompute_fantasy_cache(mc_points)
    with pytest.raises(ValueError, match="mc_points or new_mc_points"):
        gp.condition_fantasy_cache(cache, jnp.array([0.5, 0.5]))


def test_matern_half_integer_values_and_bessel_reference():
    """Half-integer MaternKernel(n=...) matches closed forms, scipy Bessel kv, and RBF limit."""
    from scipy.special import gamma, kv

    X = jnp.array([[0.0, 0.0], [0.25, 0.5], [0.9, 0.1]])
    ls = jnp.array([0.4, 0.8])
    var = 2.3
    d = np.sqrt(np.sum(((np.asarray(X)[:, None, :] - np.asarray(X)[None, :, :]) / np.asarray(ls)) ** 2, axis=-1))

    # Default n is 5 (Matérn-5/2)
    default_k = MaternKernel(lengthscales=ls, kernel_variance=var)
    assert default_k.n == 5
    assert default_k.nu == 2.5

    # Exact closed forms for n = 1, 3, 5, 7 (nu = 1/2, 3/2, 5/2, 7/2)
    s3, s5, s7 = np.sqrt(3.0), np.sqrt(5.0), np.sqrt(7.0)
    closed_forms = {
        1: np.exp(-d),
        3: (1.0 + s3 * d) * np.exp(-s3 * d),
        5: (1.0 + s5 * d + (5.0 / 3.0) * d ** 2) * np.exp(-s5 * d),
        7: (1.0 + s7 * d + (14.0 / 5.0) * d ** 2 + (7.0 * s7 / 15.0) * d ** 3) * np.exp(-s7 * d),
    }
    np.testing.assert_allclose(
        np.asarray(default_k.covariance(X, X)),
        var * closed_forms[5],
        rtol=1e-12,
        atol=1e-14,
    )
    for n, expected_corr in closed_forms.items():
        k = MaternKernel(lengthscales=ls, kernel_variance=var, n=n)
        K = np.asarray(k.covariance(X, X))
        np.testing.assert_allclose(K, var * expected_corr, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(np.diag(K), var, rtol=1e-14)

    # Higher odd n match the general Bessel formula
    for n in (9, 15):
        nu = n / 2.0
        r = np.sqrt(n) * d
        with np.errstate(invalid="ignore", divide="ignore"):
            bessel_corr = np.where(
                d == 0.0, 1.0, (2.0 ** (1.0 - nu) / gamma(nu)) * (r ** nu) * kv(nu, r)
            )
        K = np.asarray(
            MaternKernel(lengthscales=ls, kernel_variance=var, n=n).covariance(X, X)
        )
        np.testing.assert_allclose(K, var * bessel_corr, rtol=1e-11, atol=1e-13)

    # Large odd n approaches RBF
    K_large = np.asarray(
        MaternKernel(lengthscales=ls, kernel_variance=var, n=101).covariance(X, X)
    )
    K_rbf = np.asarray(
        RBFKernel(lengthscales=ls, kernel_variance=var).covariance(X, X)
    )
    np.testing.assert_allclose(K_large, K_rbf, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("bad_n", [0, -1, -5, 2, 4, 2.5, 5.0, float("inf"), True, False, "5"])
def test_matern_rejects_invalid_n(bad_n):
    """MaternKernel rejects non-odd-integer n."""
    with pytest.raises(ValueError):
        MaternKernel(n=bad_n)


@pytest.mark.parametrize("n", [1, 3, 5, 7])
def test_matern_half_integer_gp_fit_grad_and_serialization(n, tmp_path):
    """GP fitting, input/hyperparam gradients, and state_dict round-trip work for odd n."""
    X, y = generate_test_data(n_samples=20, d=2)
    gp = GP(train_x=X, train_y=y, kernel=MaternKernel(n=n), noise_std=1e-3)

    res = gp.fit(maxiter=40)
    assert np.isfinite(res["mll"])

    # Finite gradients at both an unseen point and a training point (d == 0)
    for pt in (jnp.array([0.37, 0.62]), X[0]):
        val, grad = jax.value_and_grad(gp.predict_mean)(pt)
        assert np.isfinite(float(val))
        assert np.all(np.isfinite(np.asarray(grad)))

    # State dict & save/load preserve n and predictions
    state = gp.state_dict()
    assert state["kernel_state"]["n"] == n
    restored = GP.from_state_dict(state)
    assert isinstance(restored.kernel, MaternKernel)
    assert restored.kernel.n == n
    assert restored.kernel.nu == n / 2.0
    pt = jnp.array([0.41, 0.59])
    np.testing.assert_allclose(restored.predict_mean(pt), gp.predict_mean(pt), rtol=1e-12)

    path = tmp_path / f"gp_matern_{n}"
    gp.save(str(path))
    loaded = Surrogate.load(str(path))
    assert isinstance(loaded.kernel, MaternKernel)
    assert loaded.kernel.n == n
    np.testing.assert_allclose(loaded.predict_mean(pt), gp.predict_mean(pt), rtol=1e-12)


def test_gp_predict_cov():
    """Test GP.predict_cov symmetry, raw noise_std handling, and consistency with predict_var."""
    X, y = generate_test_data(n_samples=25, d=2, seed=7)
    noise_std = 0.05
    gp = GP(train_x=X, train_y=y, kernel=RBFKernel(), noise_std=noise_std)
    gp.fit(maxiter=100)

    pts = jnp.array([[0.2, 0.3], [0.25, 0.35], [0.5, 0.5], [0.8, 0.7]])
    cov_default = gp.predict_cov(pts)
    cov_noisy = gp.predict_cov(pts, include_noise=True)
    cov_latent = gp.predict_cov(pts, include_noise=False)
    cov_std = gp.predict_cov(pts, include_noise=False, standardized=True)

    assert cov_noisy.shape == (4, 4)
    np.testing.assert_allclose(cov_default, cov_latent, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(cov_latent, cov_latent.T, atol=1e-14)
    np.testing.assert_allclose(jnp.diag(cov_noisy), gp.predict_var(pts, include_noise=True), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(jnp.diag(cov_latent), gp.predict_var(pts, include_noise=False), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(
        cov_noisy - cov_latent,
        (noise_std ** 2) * jnp.eye(len(pts)),
        rtol=1e-10,
        atol=1e-12,
    )
    np.testing.assert_allclose(cov_latent, cov_std * float(gp.y_std) ** 2, rtol=1e-12)

    # Raw noise_std is invariant to rescaling targets: scaling y and noise_std by c scales var by c^2
    c = 100.0
    gp_scaled = GP(
        train_x=X,
        train_y=c * y,
        kernel=RBFKernel(
            lengthscales=gp.kernel.lengthscales,
            kernel_variance=float(gp.kernel.kernel_variance),
        ),
        noise_std=c * noise_std,
    )
    np.testing.assert_allclose(
        gp_scaled.predict_var(pts, include_noise=True),
        (c ** 2) * gp.predict_var(pts, include_noise=True),
        rtol=1e-10,
    )
    np.testing.assert_allclose(
        gp_scaled.predict_var(pts, include_noise=False),
        (c ** 2) * gp.predict_var(pts, include_noise=False),
        rtol=1e-10,
    )


def test_gp_sample_function_realisations():
    """Test correlated GP function realisations match posterior mean/cov and handle singular cov."""
    X, y = generate_test_data(n_samples=20, d=2, seed=11)
    gp = GP(train_x=X, train_y=y, kernel=RBFKernel(), noise_std=0.05)
    gp.fit(maxiter=100)

    pts = jnp.array([[0.15, 0.2], [0.2, 0.25], [0.5, 0.5], [0.85, 0.8]])
    n_mc = 5000
    draws = gp.sample_function_realisations(
        pts, n_realisations=n_mc, include_noise=False, rng=np.random.default_rng(123)
    )
    assert draws.shape == (n_mc, 4)

    expected_mean = np.asarray(gp.predict_mean(pts))
    expected_cov = np.asarray(gp.predict_cov(pts, include_noise=False))
    scale = np.sqrt(np.maximum(np.diag(expected_cov), 1e-12))
    np.testing.assert_allclose(
        draws.mean(axis=0),
        expected_mean,
        atol=float(5.0 * np.max(scale) / np.sqrt(n_mc) + 1e-4),
    )
    np.testing.assert_allclose(
        np.cov(draws, rowvar=False),
        expected_cov,
        rtol=0.12,
        atol=float(0.05 * np.max(np.abs(expected_cov)) + 1e-4),
    )

    # Singular covariance (duplicate points) yields identical values at duplicates when include_noise=False
    dup_pts = jnp.array([[0.25, 0.75], [0.25, 0.75], [0.75, 0.25]])
    dup_draws = gp.sample_function_realisations(
        dup_pts, n_realisations=20, include_noise=False, rng=np.random.default_rng(9)
    )
    np.testing.assert_allclose(dup_draws[:, 0], dup_draws[:, 1], atol=1e-10)


def run_all_tests():
    """Run all GP tests."""
    print("\n" + "="*80)
    print("RUNNING ALL GP TESTS")
    print("="*80)
    
    tests = [
        test_gp_initialization,
        test_gp_fitting,
        test_gp_predictions,
        test_gp_update,
        test_gp_random_point,
        test_gp_state_dict,
        test_gp_copy,
        test_gp_different_kernels,
        test_gp_surrogate_interface,
        test_gp_optimizable_noise_and_saas,
        test_gp_custom_kernel_and_validation,
        test_gp_deferred_initialization_and_nan_filtering,
        test_gp_fantasy_var,
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            test()
            passed += 1
        except AssertionError as e:
            print(f"\n✗ TEST FAILED: {test.__name__}")
            print(f"  Error: {e}")
            failed += 1
        except Exception as e:
            print(f"\n✗ TEST ERROR: {test.__name__}")
            print(f"  Error: {e}")
            import traceback
            traceback.print_exc()
            failed += 1
    
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    print(f"Passed: {passed}/{len(tests)}")
    print(f"Failed: {failed}/{len(tests)}")
    
    if failed == 0:
        print("\n✓ ALL TESTS PASSED!")
    else:
        print(f"\n✗ {failed} test(s) failed")
    
    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1)
