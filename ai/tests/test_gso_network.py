"""Live checks against the official GSO source. Run with: pytest -m network"""

import pytest

from rai.data.adapters.gso import HttpFuelClient


@pytest.mark.network
def test_live_catalogue_has_licences():
    models = HttpFuelClient().list_models()
    assert len(models) > 1000
    for m in models:
        assert m["license_name"] and m["license_url"] and int(m["filesize"]) > 0
