from paceptron.physics.position import TYPICAL_CDA_M2, Position


def test_every_position_has_a_typical_cda() -> None:
    assert set(TYPICAL_CDA_M2) == set(Position)


def test_lower_positions_have_a_smaller_cda() -> None:
    tops, drops, time_trial = (
        TYPICAL_CDA_M2[p] for p in (Position.TOPS, Position.DROPS, Position.TIME_TRIAL)
    )
    assert 0.2 < time_trial < drops < tops < 0.45
