"""
tests/test_meidem.py
====================
Smoke tests for MEIDEM — verifies that all grids return physically
reasonable LD coefficients for the Sun (IAU 2015 parameters).

These are not precision tests — they check that:
  1. The function runs without errors
  2. The correct number of coefficients is returned
  3. Coefficients are finite and within physically plausible bounds
  4. The return dict has all expected keys
  5. Grid-specific metadata is correctly populated

Run with:
    pytest tests/test_meidem.py -v
"""

import warnings
import math
import pytest
import meidem

# ── IAU 2015 nominal solar parameters ─────────────────────────────────────────
SUN = dict(teff=5772, logg=4.438, feh=0.0)

# Cool star for PHOENIX tests
COOL_STAR = dict(teff=3800, logg=4.8, feh=0.0)

# ── Expected return dict keys ─────────────────────────────────────────────────
EXPECTED_KEYS = {
    'coefficients', 'n_coeffs', 'law', 'passband', 'grid',
    'reference', 'doi', 'teff_input', 'logg_input', 'feh_input',
    'xi', 'met', 'mod', 'geometry', 'model_set',
}


def _check_result(result, n_coeffs_expected, grid, passband, law, star=None):
    """Shared assertions for all grid tests."""
    if star is None:
        star = SUN

    # All keys present
    assert EXPECTED_KEYS == set(result.keys()), \
        f"Missing or extra keys: {set(result.keys()) ^ EXPECTED_KEYS}"

    # Correct number of coefficients
    assert result['n_coeffs'] == n_coeffs_expected
    assert len(result['coefficients']) == n_coeffs_expected

    # All coefficients are finite real numbers
    for i, c in enumerate(result['coefficients']):
        assert math.isfinite(c), f"Coefficient [{i}] is not finite: {c}"

    # Coefficients are within physically plausible bounds (-2, 2)
    for i, c in enumerate(result['coefficients']):
        assert -2.0 < c < 2.0, f"Coefficient [{i}]={c:.4f} outside plausible range (-2, 2)"

    # Metadata
    assert result['grid']     == grid
    assert result['passband'] == passband
    assert result['law']      == law
    assert result['teff_input'] == star['teff']
    assert result['logg_input'] == star['logg']
    assert result['feh_input']  == star['feh']
    assert isinstance(result['reference'], str) and len(result['reference']) > 0
    assert isinstance(result['doi'], str) and result['doi'].startswith('10.')


# ── kostogryz2022 ─────────────────────────────────────────────────────────────

class TestKostogryz2022:

    def test_power2_tess(self):
        r = meidem.get_ld_coefficients(
            **SUN, passband='TESS', grid='kostogryz2022', law='power2')
        _check_result(r, n_coeffs_expected=2, grid='kostogryz2022',
                      passband='TESS', law='power2')
        assert r['xi']  is None
        assert r['met'] is None
        assert r['mod'] is None

    def test_nonlinear_tess(self):
        r = meidem.get_ld_coefficients(
            **SUN, passband='TESS', grid='kostogryz2022', law='nonlinear')
        _check_result(r, n_coeffs_expected=4, grid='kostogryz2022',
                      passband='TESS', law='nonlinear')

    def test_power2_kepler(self):
        r = meidem.get_ld_coefficients(
            **SUN, passband='Kepler', grid='kostogryz2022', law='power2')
        _check_result(r, n_coeffs_expected=2, grid='kostogryz2022',
                      passband='Kepler', law='power2')

    def test_power2_cheops(self):
        r = meidem.get_ld_coefficients(
            **SUN, passband='CHEOPS', grid='kostogryz2022', law='power2')
        _check_result(r, n_coeffs_expected=2, grid='kostogryz2022',
                      passband='CHEOPS', law='power2')

    def test_default_law_is_power2(self):
        r = meidem.get_ld_coefficients(
            **SUN, passband='TESS', grid='kostogryz2022')
        assert r['law'] == 'power2'

    def test_out_of_grid_raises(self):
        with pytest.raises(ValueError, match="outside"):
            meidem.get_ld_coefficients(
                teff=99999, logg=4.44, feh=0.0,
                passband='TESS', grid='kostogryz2022')

    def test_invalid_passband_raises(self):
        with pytest.raises(ValueError):
            meidem.get_ld_coefficients(
                **SUN, passband='INVALID', grid='kostogryz2022')

    def test_invalid_law_raises(self):
        with pytest.raises(ValueError):
            meidem.get_ld_coefficients(
                **SUN, passband='TESS', grid='kostogryz2022', law='invalid')


# ── claret2022 ────────────────────────────────────────────────────────────────

class TestClaret2022:

    def test_power2_tess(self):
        r = meidem.get_ld_coefficients(
            **SUN, passband='TESS', grid='claret2022', xi=2.0)
        _check_result(r, n_coeffs_expected=2, grid='claret2022',
                      passband='TESS', law='power2')
        assert r['xi'] == 2.0

    def test_power2_kepler(self):
        r = meidem.get_ld_coefficients(
            **SUN, passband='Kepler', grid='claret2022', xi=2.0)
        _check_result(r, n_coeffs_expected=2, grid='claret2022',
                      passband='Kepler', law='power2')

    def test_power2_gaia_g(self):
        r = meidem.get_ld_coefficients(
            **SUN, passband='Gaia_G', grid='claret2022', xi=2.0)
        _check_result(r, n_coeffs_expected=2, grid='claret2022',
                      passband='Gaia_G', law='power2')

    def test_power2_sdss_r(self):
        r = meidem.get_ld_coefficients(
            **SUN, passband='SDSS_r', grid='claret2022', xi=2.0)
        _check_result(r, n_coeffs_expected=2, grid='claret2022',
                      passband='SDSS_r', law='power2')

    def test_power2_johnson_v(self):
        r = meidem.get_ld_coefficients(
            **SUN, passband='Johnson_V', grid='claret2022', xi=2.0)
        _check_result(r, n_coeffs_expected=2, grid='claret2022',
                      passband='Johnson_V', law='power2')

    def test_xi_warning_when_default(self):
        with pytest.warns(UserWarning, match="xi=2.0"):
            meidem.get_ld_coefficients(
                **SUN, passband='TESS', grid='claret2022')

    def test_no_warning_when_xi_explicit(self):
        # passing xi=2.0 explicitly must NOT trigger a UserWarning
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            meidem.get_ld_coefficients(
                **SUN, passband='TESS', grid='claret2022', xi=2.0)
        user_warnings = [w for w in record if issubclass(w.category, UserWarning)]
        assert len(user_warnings) == 0, \
            f"Unexpected UserWarning when xi is set explicitly: {[str(w.message) for w in user_warnings]}"

    def test_xi_in_return_dict(self):
        r = meidem.get_ld_coefficients(
            **SUN, passband='TESS', grid='claret2022', xi=2.0)
        assert r['xi'] == 2.0


# ── claret2017 ────────────────────────────────────────────────────────────────

class TestClaret2017:

    def test_quadratic_atlas_lsm(self):
        r = meidem.get_ld_coefficients(
            **SUN, passband='TESS', grid='claret2017',
            law='quadratic', mod='A', met='L', xi=2.0)
        _check_result(r, n_coeffs_expected=2, grid='claret2017',
                      passband='TESS', law='quadratic')
        assert r['xi']  == 2.0
        assert r['met'] == 'L'
        assert r['mod'] == 'A'

    def test_quadratic_atlas_pcm(self):
        r = meidem.get_ld_coefficients(
            **SUN, passband='TESS', grid='claret2017',
            law='quadratic', mod='A', met='F', xi=2.0)
        _check_result(r, n_coeffs_expected=2, grid='claret2017',
                      passband='TESS', law='quadratic')
        assert r['met'] == 'F'

    def test_4coeff_atlas(self):
        r = meidem.get_ld_coefficients(
            **SUN, passband='TESS', grid='claret2017',
            law='4coeff', mod='A', met='L', xi=2.0)
        _check_result(r, n_coeffs_expected=4, grid='claret2017',
                      passband='TESS', law='4coeff')

    def test_quadratic_phoenix_cool_star(self):
        r = meidem.get_ld_coefficients(
            **COOL_STAR, passband='TESS', grid='claret2017',
            law='quadratic', mod='P')
        _check_result(r, n_coeffs_expected=2, grid='claret2017',
                      passband='TESS', law='quadratic', star=COOL_STAR)
        assert r['xi']  is None   # PHOENIX has no xi
        assert r['mod'] == 'P'

    def test_xi_none_for_phoenix(self):
        r = meidem.get_ld_coefficients(
            **COOL_STAR, passband='TESS', grid='claret2017',
            law='quadratic', mod='P')
        assert r['xi'] is None

    def test_default_law_is_quadratic(self):
        r = meidem.get_ld_coefficients(
            **SUN, passband='TESS', grid='claret2017', xi=2.0)
        assert r['law'] == 'quadratic'

    def test_y_law_atlas_only(self):
        with pytest.raises(ValueError):
            meidem.get_ld_coefficients(
                **SUN, passband='TESS', grid='claret2017',
                law='y', mod='P')


# ── claret2011 ────────────────────────────────────────────────────────────────

class TestClaret2011:

    def test_quadratic_kepler_atlas(self):
        r = meidem.get_ld_coefficients(
            **SUN, passband='Kp', grid='claret2011',
            law='quadratic', mod='A', met='L', xi=2.0)
        _check_result(r, n_coeffs_expected=2, grid='claret2011',
                      passband='Kp', law='quadratic')
        assert r['xi']  == 2.0
        assert r['met'] == 'L'
        assert r['mod'] == 'A'

    def test_quadratic_corot(self):
        r = meidem.get_ld_coefficients(
            **SUN, passband='C', grid='claret2011',
            law='quadratic', mod='A', met='L', xi=2.0)
        _check_result(r, n_coeffs_expected=2, grid='claret2011',
                      passband='C', law='quadratic')

    def test_4coeff_kepler(self):
        r = meidem.get_ld_coefficients(
            **SUN, passband='Kp', grid='claret2011',
            law='4coeff', mod='A', met='L', xi=2.0)
        _check_result(r, n_coeffs_expected=4, grid='claret2011',
                      passband='Kp', law='4coeff')

    def test_default_law_is_quadratic(self):
        r = meidem.get_ld_coefficients(
            **SUN, passband='Kp', grid='claret2011', xi=2.0)
        assert r['law'] == 'quadratic'


# ── claret2025 ────────────────────────────────────────────────────────────────
 
class TestClaret2025:
 
    def test_power2_f277w(self):
        r = meidem.get_ld_coefficients(
            **SUN, passband='F277W', grid='claret2025', law='power2')
        _check_result(r, n_coeffs_expected=2, grid='claret2025',
                      passband='F277W', law='power2')
        assert r['xi']  is None
        assert r['met'] is None
 
    def test_power2_prism(self):
        r = meidem.get_ld_coefficients(
            **SUN, passband='PRISM', grid='claret2025', law='power2')
        _check_result(r, n_coeffs_expected=2, grid='claret2025',
                      passband='PRISM', law='power2')
 
    def test_power2_soss1(self):
        r = meidem.get_ld_coefficients(
            **SUN, passband='SOSS1', grid='claret2025', law='power2')
        _check_result(r, n_coeffs_expected=2, grid='claret2025',
                      passband='SOSS1', law='power2')
 
    def test_4coeff_f444w(self):
        r = meidem.get_ld_coefficients(
            **SUN, passband='F444W', grid='claret2025', law='4coeff')
        _check_result(r, n_coeffs_expected=4, grid='claret2025',
                      passband='F444W', law='4coeff')
 
    def test_nircam_passbands(self):
        for pb in ['F210M', 'F277W', 'F322W2', 'F444W']:
            r = meidem.get_ld_coefficients(
                **SUN, passband=pb, grid='claret2025', law='power2')
            assert len(r['coefficients']) == 2
            assert all(math.isfinite(c) for c in r['coefficients'])
 
    def test_nirspec_passbands(self):
        for pb in ['G235H', 'G235M', 'G395H', 'G395M', 'PRISM']:
            r = meidem.get_ld_coefficients(
                **SUN, passband=pb, grid='claret2025', law='power2')
            assert len(r['coefficients']) == 2
 
    def test_xi_none(self):
        r = meidem.get_ld_coefficients(
            **SUN, passband='F277W', grid='claret2025', law='power2')
        assert r['xi'] is None
 
    def test_feh_ignored(self):
        # claret2025 does not parametrize [Fe/H] — both calls should return same result
        r1 = meidem.get_ld_coefficients(
            teff=5772, logg=4.438, feh=0.0,
            passband='F277W', grid='claret2025', law='power2')
        r2 = meidem.get_ld_coefficients(
            teff=5772, logg=4.438, feh=-1.0,
            passband='F277W', grid='claret2025', law='power2')
        assert r1['coefficients'] == r2['coefficients']
 
    def test_invalid_passband_raises(self):
        with pytest.raises(ValueError):
            meidem.get_ld_coefficients(
                **SUN, passband='TESS', grid='claret2025')
 
    def test_invalid_law_raises(self):
        with pytest.raises(ValueError):
            meidem.get_ld_coefficients(
                **SUN, passband='F277W', grid='claret2025', law='quadratic')
 
    def test_out_of_grid_raises(self):
        with pytest.raises(ValueError):
            meidem.get_ld_coefficients(
                teff=99999, logg=4.44, feh=0.0,
                passband='F277W', grid='claret2025', law='power2')
 
 
# ── magic2013 ─────────────────────────────────────────────────────────────────
 
# Star within the Magic2013 grid (Teff 3935-7053, logg 1.5-5.0, [Fe/H] -3.0 to 0.0)
MAGIC_STAR = dict(teff=5777, logg=4.44, feh=0.0)
 
 
class TestMagic2013:
 
    def test_quadratic_kepler(self):
        r = meidem.get_ld_coefficients(
            **MAGIC_STAR, passband='Kepler', grid='magic2013', law='quadratic')
        _check_result(r, n_coeffs_expected=2, grid='magic2013',
                      passband='Kepler', law='quadratic', star=MAGIC_STAR)
        assert r['xi']  is None
        assert r['met'] is None
        assert r['mod'] is None
 
    def test_linear_kepler(self):
        r = meidem.get_ld_coefficients(
            **MAGIC_STAR, passband='Kepler', grid='magic2013', law='linear')
        _check_result(r, n_coeffs_expected=1, grid='magic2013',
                      passband='Kepler', law='linear', star=MAGIC_STAR)
 
    def test_4coeff_kepler(self):
        r = meidem.get_ld_coefficients(
            **MAGIC_STAR, passband='Kepler', grid='magic2013', law='4coeff')
        _check_result(r, n_coeffs_expected=4, grid='magic2013',
                      passband='Kepler', law='4coeff', star=MAGIC_STAR)
 
    def test_square_root_kepler(self):
        r = meidem.get_ld_coefficients(
            **MAGIC_STAR, passband='Kepler', grid='magic2013', law='square-root')
        _check_result(r, n_coeffs_expected=2, grid='magic2013',
                      passband='Kepler', law='square-root', star=MAGIC_STAR)
 
    def test_sdss_r(self):
        r = meidem.get_ld_coefficients(
            **MAGIC_STAR, passband='SDSS_r', grid='magic2013', law='quadratic')
        _check_result(r, n_coeffs_expected=2, grid='magic2013',
                      passband='SDSS_r', law='quadratic', star=MAGIC_STAR)
 
    def test_johnson_v(self):
        r = meidem.get_ld_coefficients(
            **MAGIC_STAR, passband='Johnson_V', grid='magic2013', law='quadratic')
        _check_result(r, n_coeffs_expected=2, grid='magic2013',
                      passband='Johnson_V', law='quadratic', star=MAGIC_STAR)
 
    def test_corot(self):
        r = meidem.get_ld_coefficients(
            **MAGIC_STAR, passband='CoRoT', grid='magic2013', law='quadratic')
        _check_result(r, n_coeffs_expected=2, grid='magic2013',
                      passband='CoRoT', law='quadratic', star=MAGIC_STAR)
 
    def test_xi_none(self):
        r = meidem.get_ld_coefficients(
            **MAGIC_STAR, passband='Kepler', grid='magic2013', law='quadratic')
        assert r['xi'] is None
 
    def test_out_of_grid_teff_raises(self):
        with pytest.raises(ValueError):
            meidem.get_ld_coefficients(
                teff=9000, logg=4.44, feh=0.0,
                passband='Kepler', grid='magic2013', law='quadratic')
 
    def test_out_of_grid_feh_raises(self):
        with pytest.raises(ValueError):
            meidem.get_ld_coefficients(
                teff=5777, logg=4.44, feh=0.5,
                passband='Kepler', grid='magic2013', law='quadratic')
 
    def test_invalid_passband_raises(self):
        with pytest.raises(ValueError):
            meidem.get_ld_coefficients(
                **MAGIC_STAR, passband='TESS', grid='magic2013')
 
    def test_invalid_law_raises(self):
        with pytest.raises(ValueError):
            meidem.get_ld_coefficients(
                **MAGIC_STAR, passband='Kepler', grid='magic2013', law='logarithmic')
 
 
 # ── API general ───────────────────────────────────────────────────────────────
 
class TestAPI:
 
    def test_invalid_grid_raises(self):
        with pytest.raises(ValueError, match="not supported"):
            meidem.get_ld_coefficients(
                **SUN, passband='TESS', grid='invalid_grid')
 
    def test_grid_name_case_insensitive(self):
        r = meidem.get_ld_coefficients(
            **SUN, passband='TESS', grid='Kostogryz2022', law='power2')
        assert r['grid'] == 'kostogryz2022'
 
    def test_available_grids_returns_list(self):
        grids = meidem.available_grids(verbose=False)
        assert isinstance(grids, list)
        assert 'kostogryz2022' in grids
        assert 'claret2022'    in grids
        assert 'claret2017'    in grids
        assert 'claret2011'    in grids
        assert 'claret2025'    in grids  
        assert 'magic2013'     in grids  
 
    def test_available_laws_returns_list(self):
        laws = meidem.available_laws('claret2017', verbose=False)
        assert isinstance(laws, list)
        assert 'quadratic' in laws
        assert '4coeff'    in laws
 
    def test_available_passbands_returns_list(self):
        pbs = meidem.available_passbands('claret2022', verbose=False)
        assert isinstance(pbs, list)
        assert 'TESS'   in pbs
        assert 'Gaia_G' in pbs
 
    def test_available_laws_invalid_grid_raises(self):
        with pytest.raises(ValueError):
            meidem.available_laws('invalid_grid')
 
    def test_available_passbands_invalid_grid_raises(self):
        with pytest.raises(ValueError):
            meidem.available_passbands('invalid_grid')


# ── Source paper DOIs ─────────────────────────────────────────────────────────

# Checked against the publisher page or Crossref record of each paper
EXPECTED_DOIS = {
    'kostogryz2022': '10.1051/0004-6361/202243722',
    'claret2022'   : '10.1051/0004-6361/202243827',
    'claret2017'   : '10.1051/0004-6361/201629705',
    'claret2011'   : '10.1051/0004-6361/201116451',
    'claret2025'   : '10.1051/0004-6361/202554770',
    'magic2013'    : '10.1051/0004-6361/201423804',
}


def test_grid_dois():
    assert {k: g['doi'] for k, g in meidem._GRIDS.items()} == EXPECTED_DOIS


def test_magic2013_rejects_stars_cooler_than_grid():
    with pytest.raises(ValueError):
        meidem.get_ld_coefficients(
            teff=2500, logg=4.8, feh=-2.5,
            passband='Kepler', grid='magic2013', law='quadratic')


# ── Every advertised passband and law ─────────────────────────────────────────

# Each passband with the first law, then each law with the first passband
ADVERTISED = [
    (grid, passband, info['laws'][0])
    for grid, info in meidem._GRIDS.items() for passband in info['passbands']
] + [
    (grid, info['passbands'][0], law)
    for grid, info in meidem._GRIDS.items() for law in info['laws'][1:]
]


@pytest.mark.parametrize('grid, passband, law', ADVERTISED)
def test_advertised_passbands_and_laws_work(grid, passband, law):
    r = meidem.get_ld_coefficients(
        **SUN, passband=passband, grid=grid, law=law, xi=2.0)
    assert all(math.isfinite(c) for c in r['coefficients'])


def test_claret2022_2mass_k_matches_table_node():
    # Table 3 of Claret & Southworth (2022): Teff=5750, logg=4.5, Z=0, xi=2
    r = meidem.get_ld_coefficients(
        teff=5750, logg=4.5, feh=0.0, passband='2MASS_K', grid='claret2022', xi=2.0)
    assert r['coefficients'] == pytest.approx([0.5442, 0.2970], abs=1e-6)


def test_claret2011_gravity_darkening_matches_table_node():
    # tabley of Claret & Bloemen (2011): logTeff=3.628, logg=4.5, Z=0, xi=2, ATLAS, Kp
    r = meidem.get_ld_coefficients(
        teff=10**3.628, logg=4.5, feh=0.0, passband='Kp', grid='claret2011', law='y', xi=2.0)
    assert r['coefficients'] == pytest.approx([0.5341], abs=1e-6)


@pytest.mark.parametrize('passband', ['S1', 'S2'])
def test_claret2011_spitzer_is_atlas_only(passband):
    with pytest.raises(ValueError, match='only available for mod'):
        meidem.get_ld_coefficients(
            **SUN, passband=passband, grid='claret2011', mod='P')


# ── claret2017 PHOENIX geometry ───────────────────────────────────────────────

# Table nodes of Claret (2017), 4coeff law, Teff=4000, logg=4.5 (PHOENIX-COND)
PHOENIX_4COEFF_NODES = {
    'quasi-spherical': [2.3134, -3.3664, 3.1591, -1.0559],
    'r-method'       : [1.0153, -0.7638, 0.8767, -0.3186],
    'spherical'      : [5.0686, -8.7456, 7.6197, -2.3922],
}


def _phoenix2017(teff, logg, law='4coeff', **kwargs):
    return meidem.get_ld_coefficients(
        teff=teff, logg=logg, feh=0.0, passband='TESS',
        grid='claret2017', law=law, mod='P', **kwargs)


@pytest.mark.parametrize('geometry, expected', PHOENIX_4COEFF_NODES.items())
def test_claret2017_phoenix_geometry_matches_table_node(geometry, expected):
    r = _phoenix2017(4000, 4.5, geometry=geometry)
    assert r['coefficients'] == pytest.approx(expected, abs=1e-6)
    assert r['geometry'] == geometry


def test_claret2017_phoenix_default_is_quasi_spherical():
    r = _phoenix2017(4000, 4.5)
    assert r['coefficients'] == pytest.approx(PHOENIX_4COEFF_NODES['quasi-spherical'], abs=1e-6)
    assert r['geometry'] == 'quasi-spherical'


@pytest.mark.parametrize('law', ['linear', 'quadratic', 'square-root', 'logarithmic', '4coeff'])
def test_claret2017_phoenix_has_one_value_per_node(law):
    from meidem.grids.claret2017 import Claret2017Grid
    grid = Claret2017Grid(law=law, mod='P')
    for table in (grid._df, grid._drift):
        assert not table.duplicated(['Teff', 'logg']).any()


def test_claret2017_phoenix_cond_from_2300_and_drift_below():
    # Quasi-spherical quadratic nodes at logg=2.5: COND and DRIFT differ at 2300 K
    cond = _phoenix2017(2300, 2.5, law='quadratic')['coefficients']
    assert cond == pytest.approx([0.3685, 0.5069], abs=1e-6)
    # Just below 2300 K the value follows the DRIFT node at 2300 K, not the COND one
    drift = _phoenix2017(2299.999, 2.5, law='quadratic')['coefficients']
    assert drift == pytest.approx([0.7666, 0.2018], abs=1e-4)


def test_claret2017_spherical_needs_4coeff():
    with pytest.raises(ValueError, match='4coeff'):
        _phoenix2017(4000, 4.5, law='quadratic', geometry='spherical')


def test_claret2017_invalid_geometry_raises():
    with pytest.raises(ValueError, match='geometry'):
        _phoenix2017(4000, 4.5, geometry='flat')


def test_geometry_is_none_for_other_grids():
    r = meidem.get_ld_coefficients(**SUN, passband='TESS', grid='kostogryz2022')
    assert r['geometry'] is None


# ── kostogryz2022 model sets ──────────────────────────────────────────────────

# Table nodes of Kostogryz et al. (2022), TESS, Teff=5800, logg=4.5, [M/H]=0
KOSTOGRYZ_NODES = [
    (1, 'power2',    [0.659561, 0.580141]),
    (2, 'power2',    [0.654080, 0.592552]),
    (1, 'nonlinear', [0.606155, -0.198026, 0.594143, -0.328492]),
    (2, 'nonlinear', [0.603003, -0.224857, 0.632300, -0.338845]),
]


@pytest.mark.parametrize('model_set, law, expected', KOSTOGRYZ_NODES)
def test_kostogryz_model_set_matches_table_node(model_set, law, expected):
    r = meidem.get_ld_coefficients(
        teff=5800, logg=4.5, feh=0.0, passband='TESS', law=law, model_set=model_set)
    assert r['coefficients'] == pytest.approx(expected, abs=2e-6)
    assert r['model_set'] == model_set


@pytest.mark.parametrize('law, expected', [(n[1], n[2]) for n in KOSTOGRYZ_NODES if n[0] == 2])
def test_kostogryz_laws_use_the_same_set_by_default(law, expected):
    r = meidem.get_ld_coefficients(teff=5800, logg=4.5, feh=0.0, passband='TESS', law=law)
    assert r['coefficients'] == pytest.approx(expected, abs=2e-6)


def test_kostogryz_invalid_model_set_raises():
    with pytest.raises(ValueError, match='model_set'):
        meidem.get_ld_coefficients(**SUN, passband='TESS', model_set=3)


# ── Requests that a grid cannot answer must not return other values ───────────

@pytest.mark.parametrize('kwargs, message', [
    (dict(grid='claret2017', passband='Kepler', xi=2.0), 'passband'),
    (dict(grid='claret2022', passband='TESS', law='quadratic', xi=2.0), 'law'),
    (dict(grid='claret2017', passband='TESS', law='4coeff', met='F', xi=2.0), 'Least-Squares'),
    (dict(grid='claret2017', passband='TESS', law='4coeff', met='F', mod='P'), 'Least-Squares'),
    (dict(grid='claret2011', passband='Kp', law='4coeff', met='F', xi=2.0), 'Least-Squares'),
    (dict(grid='claret2011', passband='Kp', law='y', xi=1.0), 'xi=1.0'),
])
def test_unavailable_combinations_raise(kwargs, message):
    with pytest.raises(ValueError, match=message):
        meidem.get_ld_coefficients(**SUN, **kwargs)


@pytest.mark.parametrize('grid, passband', [
    ('claret2022', 'TESS'), ('claret2017', 'TESS'), ('claret2011', 'Kp')])
def test_xi_other_than_2_needs_solar_metallicity(grid, passband):
    with pytest.raises(ValueError, match='use xi=2.0'):
        meidem.get_ld_coefficients(
            teff=5772, logg=4.438, feh=-0.5, passband=passband, grid=grid, xi=1.0)


def test_claret2025_warns_about_metallicity():
    with pytest.warns(UserWarning, match='solar metallicity'):
        meidem.get_ld_coefficients(
            teff=5772, logg=4.438, feh=-0.5, passband='PRISM', grid='claret2025')


def test_returned_labels_are_normalised():
    r = meidem.get_ld_coefficients(
        **SUN, passband='Kp', grid='claret2011', law='Quadratic', met='l', mod='a', xi=2.0)
    assert (r['law'], r['met'], r['mod']) == ('quadratic', 'L', 'A')


def test_claret2022_reports_xi_even_if_mod_is_given():
    r = meidem.get_ld_coefficients(
        **SUN, passband='TESS', grid='claret2022', xi=2.0, mod='P')
    assert r['xi'] == 2.0 and r['mod'] == 'A'


def test_gravity_darkening_has_no_fitting_method():
    r = meidem.get_ld_coefficients(
        **SUN, passband='TESS', grid='claret2017', law='y', xi=2.0)
    assert r['met'] is None


@pytest.mark.parametrize('grid, passband', [
    ('claret2022', 'TESS'), ('claret2017', 'TESS'), ('claret2011', 'Kp')])
@pytest.mark.parametrize('xi', [0.0, 1.0, 2.0, 4.0, 8.0])
def test_every_xi_works_for_solar_metallicity(grid, passband, xi):
    r = meidem.get_ld_coefficients(**SUN, passband=passband, grid=grid, xi=xi)
    assert all(math.isfinite(c) for c in r['coefficients'])
    assert r['xi'] == xi
