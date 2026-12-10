"""8c cross-page checks against actual data and meaningful filter changes."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'app'))


def test_current_aggregates_and_all_map_scopes_reconcile():
    from lib import data
    banks = data.banks_latest()
    eligible = banks[banks.in_total.fillna(False) & banks.LNLSGR.gt(0) & banks.loss_total.notna()]
    summary = data.group_forecast()
    for group in ('toutes', 'top100', 'hors_top100'):
        selected = eligible if group == 'toutes' else eligible[eligible.group == group]
        assert summary.loc[group, 'forecast'] == pytest.approx(np.average(selected.loss_total, weights=selected.LNLSGR))
        obs = selected[selected.NTLNLSQR.notna()]
        assert summary.loc[group, 'realized_q'] == pytest.approx(np.average(obs.NTLNLSQR, weights=obs.LNLSGR))
        for stat in ('median', 'weighted'):
            states = data.state_forecast(group, stat).set_index('STALP')
            for state, subset in selected.groupby('STALP'):
                expected = subset.loss_total.median() if stat == 'median' else np.average(subset.loss_total, weights=subset.LNLSGR)
                assert states.loc[state, 'forecast'] == pytest.approx(expected)
                assert states.loc[state, 'n_banks'] == len(subset)


@pytest.mark.full_data
def test_funnel_and_panel_control_reconcile_to_sources():
    from lib import data, method
    from srt_ml import panel
    targets = pd.read_parquet(panel.TARGETS_FILE, columns=['eligible'])
    funnel = data.table('method_funnel.parquet')
    assert funnel.iloc[0]['rows'] == len(targets)
    assert funnel.iloc[-1]['rows'] == targets.eligible.sum()
    assert funnel.rows.is_monotonic_decreasing
    fed = panel.fed_rates()
    control = data.table('method_control.parquet')
    for group, key in [('toutes', 'all'), ('top100', 'top100'), ('hors_top100', 'rest')]:
        s = control[control.group == group].set_index('date')
        expected = fed[key].copy()
        expected.index = expected.index.to_timestamp(how='end').normalize()
        assert np.allclose(s.fed, expected.reindex(s.index))
        stats = method.control_stats(s)
        # 166 matched quarters at 8c (1985 Q1-2026 Q2); one more with each quarter added by Update data
        assert stats['n'] >= 166 and stats['corr'] > .99 and stats['mae'] < .03


def _chart(at, key):
    return next(e.proto.spec for e in at.get('plotly_chart') if key in e.proto.id)


@pytest.mark.parametrize('light', [False, True])
def test_overview_and_method_filters_change_real_chart_data(light):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / 'app/main.py'), default_timeout=60)
    at.session_state['light_mode'] = light
    at.run().switch_page('app_pages/1_Overview.py').run()
    assert not at.exception
    before = _chart(at, 'overview_map')
    at.selectbox(key='overview_statistic').select('weighted').run()
    assert not at.exception and before != _chart(at, 'overview_map')
    before = _chart(at, 'overview_map')
    at.selectbox(key='overview_group').select('top100').run()
    assert not at.exception and before != _chart(at, 'overview_map')
    before = _chart(at, 'overview_history')
    at.slider(key='overview_years').set_range(2007, 2021).run()
    assert not at.exception and before != _chart(at, 'overview_history')
    at.switch_page('app_pages/6_Data_and_method.py').run()
    assert not at.exception
    before = _chart(at, 'method_control')
    at.selectbox(key='method_group').select('hors_top100').run()
    assert not at.exception and before != _chart(at, 'method_control')


def test_missing_method_snapshots_are_explicit(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    from lib import components, data
    monkeypatch.setattr(components, 'require_data', lambda: True)
    monkeypatch.setattr(data, 'DASH', tmp_path)
    at = AppTest.from_file(str(ROOT / 'app/app_pages/6_Data_and_method.py')).run()
    assert not at.exception
    assert any('Method data are unavailable' in e.value for e in at.error)


def test_cache_invalidates_when_prepared_file_changes(monkeypatch, tmp_path):
    from lib import data
    monkeypatch.setattr(data, 'DASH', tmp_path)
    path = tmp_path / 'changed.parquet'
    pd.DataFrame({'value': [1]}).to_parquet(path)
    assert data.table('changed.parquet').value.tolist() == [1]
    pd.DataFrame({'value': [2, 3]}).to_parquet(path)
    assert data.table('changed.parquet').value.tolist() == [2, 3]


def test_missing_observations_remain_gaps_in_shared_line_charts():
    from lib import charts as C
    frame = pd.DataFrame({'date': pd.date_range('2020-01-01', periods=3), 'loss': [1.0, np.nan, 2.0]})
    fig = C.line_chart(frame, 'date', [C.Series('loss', 'Observed')])
    assert len(fig.data[0].y) == 3 and np.isnan(fig.data[0].y[1])
    assert fig.data[0].connectgaps is False


def test_map_embeds_all_state_geometry_without_remote_basemap():
    import base64
    import json
    from lib import charts as C
    url = C._map_config()['topojsonURL']
    assert url.startswith('data:application/json;base64,') and url.endswith('#')
    topo = json.loads(base64.b64decode(url.split(',', 1)[1].split('#')[0]))
    assert {g['id'] for g in topo['objects']['subunits']['geometries']} == set(C.STATE_NAMES)
    fig = C.choropleth_us(pd.DataFrame({'state':['NY','TX'], 'forecast':[.2,.4]}), 'state', 'forecast')
    assert fig.data[0].locationmode == 'USA-states'
