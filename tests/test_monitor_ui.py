from pathlib import Path
import re

HTML = (Path(__file__).resolve().parents[1] / 'deepft8/dashboard/monitor.html').read_text()


def test_local_snr():
    assert 'h.snr' in HTML and 'h.estimated' in HTML
    assert 'dB' in HTML and 'SNR' in HTML


def test_dashboard_is_self_contained_and_has_live_refresh():
    assert '<style>' in HTML and '<script>' in HTML
    assert not re.search(r'<script[^>]+src=|<link[^>]+stylesheet|https?://', HTML)
    assert '/api?minutes=${encodeURIComponent' in HTML
    assert 'setInterval' in HTML and '3000' in HTML


def test_dashboard_exposes_repeat_trails_and_comparison_panels():
    for token in ('repeat', 'trail', 'recent', 'hits', 'cqs', 'slots', 'wins', 'wOnly', 'dOnly'):
        assert token in HTML
    assert 'textContent' in HTML


def test_time_filter_search_and_recent_selection_are_wired():
    for token in ('minutes', 'search', 'addEventListener', 'selected'):
        assert token in HTML
    assert 'value="0"' in HTML and 'value="15"' in HTML and 'value="60"' in HTML


def test_coverage_and_totals():
    assert 'data.repeat' in HTML and 'data.w' in HTML and 'data.d' in HTML
    assert 'Receiving' in HTML


def test_dashboard_has_status_and_accessible_responsive_structure():
    assert 'aria-label' in HTML and 'viewport' in HTML and '@media' in HTML
    for token in ('offline', 'stale', 'empty'):
        assert token in HTML.lower()
