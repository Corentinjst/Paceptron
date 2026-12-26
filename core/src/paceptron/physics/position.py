"""Typical CdA by riding position, for riders without a power meter.

These are estimates, never to be shown as the rider's measured CdA. They are rounded from
the wind-tunnel values of Jeukendrup and Martin (2001) for one rider with their bike: 0.358
on the tops, 0.307 in the drops, 0.240 to 0.269 on time-trial bars, as tabulated by
Defraeye et al. (2010), https://doi.org/10.1016/j.jbiomech.2010.01.025.

They were chosen because one study covers the three positions. The spread between riders is
large: Defraeye et al. themselves measure 0.270, 0.243 and 0.211 on another rider.
"""

from enum import StrEnum


class Position(StrEnum):
    TOPS = "tops"
    """Hands on the upper part of the handlebar."""
    DROPS = "drops"
    """Hands on the lower, curved part of the handlebar."""
    TIME_TRIAL = "time_trial"
    """Forearms resting on time-trial bars."""


TYPICAL_CDA_M2 = {
    Position.TOPS: 0.36,
    Position.DROPS: 0.31,
    Position.TIME_TRIAL: 0.25,
}
