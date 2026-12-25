from skill_discriminator.pt import _requires_network
from skill_discriminator.pt_evidence import positive_claim


def test_network_requirement_polarity():
    assert _requires_network("Cannot run without internet.")
    assert _requires_network("不需要联网，但导出时必须联网。")
    assert not _requires_network("Does not require internet access.")
    assert not _requires_network("无需联网。")


def test_negative_requirement_is_not_negative_capability():
    assert positive_claim("Renders diagrams and does not require network access.")
    assert not positive_claim("Does not support rendering diagrams.")
    assert not positive_claim("For rendering diagrams use another skill.")
