import pytest
from skill_discriminator.route_fusion import fuse_routes


def test_independent_votes():
    assert fuse_routes([["a", "b"], ["c", "b"]], limit=1) == ["b"]
    assert fuse_routes([["a", "b", "b", "b"]]) == ["a", "b"]
    assert fuse_routes([[], []]) == []
    assert fuse_routes([["a"], ["b"]], limit=0) == []


def test_identity_and_ties():
    assert fuse_routes([["b"], ["a"]]) == ["b", "a"]
    with pytest.raises(ValueError):
        fuse_routes([[""]])
    with pytest.raises(TypeError):
        fuse_routes(["skill"])
