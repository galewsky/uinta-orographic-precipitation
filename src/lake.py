"""Scale estimates for one lake crossing. A millimeter of liquid water is 1 kg m⁻²."""

LATENT_HEAT = 2.5e6  # J kg⁻¹, as in the discussion


def crossing_hours(fetch_km=190.0, speed_ms=7.5):
    if fetch_km <= 0 or speed_ms <= 0:
        raise ValueError("Fetch and along-track speed must be positive")
    return fetch_km * 1000 / speed_ms / 3600


def evaporated_mm(flux_w_m2, hours):
    """Integrated surface supply before any loss to precipitation."""
    return flux_w_m2 * (hours * 3600) / LATENT_HEAT


def required_flux(water_mm, hours):
    """Mean latent heat flux in W m⁻² if the lake supplied the full increment."""
    if hours <= 0:
        raise ValueError("The crossing duration must be positive")
    return water_mm * LATENT_HEAT / (hours * 3600)
