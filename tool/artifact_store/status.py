"""Whether the store can be used: the endpoint answers, the key is accepted and both buckets are there.

Each bucket is listed, because the answer names its cause; a head request refuses a wrong key without one.
"""

from .refusal import Refusal

# What a refusal of the listing says about the bucket.
_BUCKET_STATES = {"bucket_missing": "missing", "store_access_denied": "access_denied"}
_UNCHECKED = "unchecked"


async def status(client, configuration) -> dict:
    """The report of the three checks; ``problems`` is empty when the store can be used."""
    report = {"endpoint": {"url": configuration.endpoint, "reachable": None}, "credentials": _UNCHECKED,
              "buckets": [{"role": role, "name": name, "state": _UNCHECKED}
                          for role, name in (("data", configuration.data_bucket),
                                             ("model", configuration.model_bucket))],
              "problems": []}
    for bucket in report["buckets"]:
        try:
            await client.probe(bucket["name"])
            bucket["state"] = "present"
        except Refusal as refusal:
            report["problems"].append({"name": refusal.name, "detail": refusal.detail})
            if refusal.name == "endpoint_unreachable":
                report["endpoint"]["reachable"] = False
                break
            report["endpoint"]["reachable"] = True
            if refusal.name == "credentials_invalid":
                report["credentials"] = "invalid"
                break
            if refusal.name not in _BUCKET_STATES:
                continue
            bucket["state"] = _BUCKET_STATES[refusal.name]
        report["endpoint"]["reachable"] = True
        report["credentials"] = "valid"
    return report
