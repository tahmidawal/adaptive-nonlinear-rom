"""The decoder itself: shapes, the leaf-size feature, and that the per-point and batched decoders agree."""
import jax
import jax.numpy as jnp
import numpy as np

from lpt import model as M


def test_weights_have_8_latents_and_four_encoders(params):
    assert M.latent_size(params) == 8
    assert sorted(params['enc']) == ['3', '4', '5', '6']


def test_leaf_size_feature_spans_minus1_to_1_on_trained_levels():
    assert np.isclose(M.cfeat(3), -1.0) and np.isclose(M.cfeat(6), 1.0)
    # a 4x smaller viscosity is the same as two levels finer -> zero-shot transfer uses levels 5..8 at nu = 2.5e-4
    assert np.isclose(M.cfeat(5, 2.5e-4), M.cfeat(3, 1e-3))


def test_point_decoder_equals_batched_decoder(params):
    dec = params['dec']
    z = jnp.asarray(np.random.default_rng(0).normal(size=8))
    c = float(M.cfeat(4))
    xi = jnp.asarray(np.random.default_rng(1).random((50, 2)))
    batched = M.decode(dec, z, c, xi)
    Hz = M.hyper(dec, z, c)
    pointwise = jax.vmap(lambda x: M.decode_point(dec, Hz, x))(xi)
    assert np.abs(batched - pointwise).max() < 1e-12


def test_encoders_map_each_level_to_a_latent(params):
    for l in (3, 4, 5, 6):
        m = 1024 >> l
        Y = jnp.asarray(np.random.default_rng(l).normal(size=(2, m, m)))
        assert M.encode(params['enc'][str(l)], Y).shape == (2, 8)


def test_normalize_gives_zero_mean_unit_std():
    P = jnp.asarray(np.random.default_rng(0).normal(3., 2., size=(4, 16, 16)))
    Y, a, s = M.normalize(P)
    assert np.abs(Y.mean((1, 2))).max() < 1e-12 and np.abs(Y.std((1, 2)) - 1).max() < 1e-9
    assert np.abs(a[:, None, None] + s[:, None, None] * Y - P).max() < 1e-9
