# Device resolution

API users can request a device timeline at a cutoff.

## Sub-features

- device-resolve returns the device and dated evidence.

## How to get to it (user POV)

GET /api/entities/resolve with a K-number and as-of date.

## Driving it with curl

Preconditions: doctor passed and the sample has pre-cutoff reports.

- **Resolve.** Run `curl -fsS "$url/api/entities/resolve?k_number=K111386&as_of_date=2022-03-18" -o "$proof/device.json"`.
  Require HTTP 200, K111386 in entity and a nonempty timeline with no later month than March 2022.

## Gotchas

Quote the URL so the shell preserves the cutoff parameter.
