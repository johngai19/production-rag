from prag.security.acl import visible, visibility_truth_table

EXPECTED = {
    (True, "tenant", True): True, (True, "tenant", False): True,
    (True, "role", True): True, (True, "role", False): False,
    (True, "public", True): True, (True, "public", False): True,
    (False, "tenant", True): False, (False, "tenant", False): False,
    (False, "role", True): False, (False, "role", False): False,
    (False, "public", True): True, (False, "public", False): True,
}


def test_truth_table_matches_expected():
    rows = visibility_truth_table()
    assert len(rows) == 12
    for same, vis, role_match, got in rows:
        assert got == EXPECTED[(same, vis, role_match)], (same, vis, role_match)


def test_missing_fields_are_strictest():
    assert not visible({"tenant": "A"}, {"tenant": "A", "role": "engineer"})          # 缺 visibility
    assert not visible({"visibility": "tenant"}, {"tenant": "A"})                     # 缺 tenant
    assert not visible({"tenant": "A", "visibility": "tenant"}, {"role": "engineer"})  # 会话没有租户
    assert not visible({"tenant": "A", "visibility": "role"}, {"tenant": "A", "role": None})
