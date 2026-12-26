"""Air density, which scales the aerodynamic drag.

Warm air and high altitude mean thinner air, so less drag: about 10% less at 1000 m than
at sea level.
"""

from typing import overload

from paceptron.ingestion.geo import FloatArray

_SEA_LEVEL_PRESSURE_PA = 101_325.0
_DRY_AIR_GAS_CONSTANT = 287.05
_KELVIN = 273.15

STANDARD_TEMPERATURE_C = 15.0


@overload
def air_density_kg_m3(elevation_m: float, temperature_c: float = ...) -> float: ...
@overload
def air_density_kg_m3(elevation_m: FloatArray, temperature_c: float = ...) -> FloatArray: ...
def air_density_kg_m3(
    elevation_m: float | FloatArray, temperature_c: float = STANDARD_TEMPERATURE_C
) -> float | FloatArray:
    """Density of dry air, with the standard-atmosphere pressure at this elevation.

    Weather-related pressure changes and humidity are ignored (a few percent at most).
    """
    pressure = _SEA_LEVEL_PRESSURE_PA * (1.0 - 2.25577e-5 * elevation_m) ** 5.25588
    return pressure / (_DRY_AIR_GAS_CONSTANT * (temperature_c + _KELVIN))
