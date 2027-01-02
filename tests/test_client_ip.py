from core.client_ip import client_ip

PROXY = "10.0.0.1"


def test_forwarding_headers_ignored_without_trusted_header():
    headers = {"CF-Connecting-IP": "203.0.113.5",
               "X-Forwarded-For": "203.0.113.5"}
    assert client_ip(PROXY, headers) == PROXY


def test_trusted_header_separates_clients_behind_one_proxy():
    first = client_ip(PROXY, {"CF-Connecting-IP": "203.0.113.5"},
                      "CF-Connecting-IP")
    second = client_ip(PROXY, {"CF-Connecting-IP": "2001:db8::1"},
                       "CF-Connecting-IP")
    assert (first, second) == ("203.0.113.5", "2001:db8::1")


def test_missing_or_invalid_value_falls_back_to_peer():
    for headers in ({}, {"CF-Connecting-IP": "not-an-ip"}):
        assert client_ip(PROXY, headers, "CF-Connecting-IP") == PROXY
