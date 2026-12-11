# Security Policy

Full vulnerability-disclosure policy lives on the website:

- **Policy:** <https://engrava.ai/security/>
- **Machine-readable (RFC 9116):** <https://engrava.ai/.well-known/security.txt>

This file is the GitHub-side pointer so that the "Report a vulnerability"
surface in the Security tab resolves. The website is the source of truth
for the disclosure process (contacts, timelines, embargo and credit) and
is updated when that process changes; if the two ever diverge on the
process, trust the website. The scope for this repository is the one set
in this file.

## Supported versions

Security fixes are made for the 0.1.x release line.

## In scope

- The `engrava-integrations` Python package on PyPI and its source in
  this repository.

## Out of scope

- `engrava` itself - report it under the
  [engrava security policy](https://github.com/sovantica/engrava/blob/main/SECURITY.md).
- The agent frameworks this package adapts - report upstream to the
  vendor.
- Sovantica-wide infrastructure - email **security@sovantica.ai** once
  the studio policy is live.

## Reporting

Preferred channel: email **security@engrava.ai** with:

- A short description of the issue and its impact.
- Reproduction steps, affected version (`pip show engrava-integrations`)
  or commit SHA, and a synthetic proof-of-concept if you have one.
- Your preferred contact and whether you want public credit in the
  advisory.

Do not post reproduction steps or proof-of-concept payloads in a public
issue or pull request while the finding is open.

## Out-of-band channel

If email is compromised or unreachable, open a private
[GitHub Security Advisory][advisories]. Do not open a public issue for
a live vulnerability.

[advisories]: https://github.com/sovantica/engrava-integrations/security/advisories

## What to expect

- Initial acknowledgment within three business days.
- A status update within ten business days with a triage severity and
  a rough fix timeline.
- Default embargo window: ninety days from initial report, extendable
  by mutual agreement for findings that require cross-ecosystem
  coordination.
- Credit in the release note and, if the finding warrants a CVE, in the
  advisory. Anonymous reports are equally welcome.

engrava-integrations is developed by a small team. Complex fixes can take
weeks. You will be told what is happening and when a release is expected,
rather than left on a silent thread.

See <https://engrava.ai/security/> for the full policy surface.
