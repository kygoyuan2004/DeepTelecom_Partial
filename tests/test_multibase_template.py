from deeptelecom.catalog import preset


def test_multibase_signal_template_has_four_transmitters():
    config = preset("signal_multibase")
    assert [tx.name for tx in config.channel.transmitters] == [
        "bs-001",
        "bs-002",
        "bs-003",
        "bs-004",
    ]
    assert len(config.channel.receivers) == 2

