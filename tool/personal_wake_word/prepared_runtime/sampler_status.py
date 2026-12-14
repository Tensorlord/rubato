"""Which sampler status a head must have been trained with to be installed on the phone.

Sampler settings with status `experiment` may drive training runs, but only a head trained with
`owner_accepted` settings is installed. `sampler_status_installable` is the one place that
says so; head export asks here and nothing else compares a status with the literal. It lives in
`prepared_runtime` because head export does, and that package imports nothing from the package root.
`sampler_settings.sampler_status_trains` is the matching rule for which statuses may train.
"""

ACCEPTED_STATUS = "owner_accepted"


def sampler_status_installable(status):
    """Whether a head trained with a sampler of this status may be exported for installation."""
    return status == ACCEPTED_STATUS
