# Security policy

FaceAlbumManager is a **local** application. It binds to `127.0.0.1` by default,
stores everything in `data/` and never uploads media. The threat model is still
worth stating, because a face database is sensitive by nature.

## Supported versions

| Version | Supported |
| ------- | --------- |
| 1.x     | Yes       |

## Reporting a vulnerability

Please do not open a public issue for security problems. Contact the maintainers
privately (for example through a GitHub security advisory) with:

- affected version or commit
- a description of the impact
- reproduction steps that do not contain personal media
- any suggested fix

You can expect an acknowledgement within a few days and a coordinated
disclosure once a fix is ready.

## Security model

- **Local only by default.** The launcher binds `127.0.0.1`. Changing `FAM_HOST`
  to `0.0.0.0` exposes an unauthenticated API to your network — only do that on
  a trusted LAN, and put a reverse proxy with authentication in front of it.
- **Single-user access code.** The calculator screen posts a code to
  `/api/auth/unlock`. It is a UI gate for shoulder-surfing protection, not a
  user account system. There are no roles, sessions or CSRF tokens because the
  app assumes one local operator.
- **Filesystem access.** The API can browse directories and read media files
  that the service account can reach. Run it as your own user, never as root or
  Administrator.
- **Model supply chain.** Model weights are downloaded manually. Verify the
  archive checksum from the InsightFace release before extracting.
- **Backups.** Database snapshots in `data/backups/` contain names, media paths
  and embeddings. Treat them with the same care as the originals; prune them via
  `POST /api/backups/prune`.

## Hardening checklist

- [ ] Change the generated access code if you share the machine.
- [ ] Keep `FAM_HOST=127.0.0.1` unless you really need LAN access.
- [ ] Do not commit `config/config.json`, `data/`, `cache/` or `exports/`.
- [ ] Keep Python and the wheels in `requirements*.txt` up to date.
- [ ] Review `logs/` before sharing diagnostics: paths and file names appear there.
