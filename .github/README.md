# Radler (GitHub copy)

This is a copy of [Radler](https://git.astron.nl/RD/radler), which is developed on ASTRON's GitLab. See the upstream [README](../README.md) and the [documentation](https://radler.readthedocs.io/).

| Branch | Contents |
|---|---|
| [`main`](https://github.com/AlecThomson/radler/tree/main) | Exact copy of `main` on GitLab. Do not commit to it. |
| `github` (default) | `main` plus the two files below. The Radler source is unchanged. |
| [`extract-polarization`](https://github.com/AlecThomson/radler/tree/extract-polarization) | `main` plus `ComponentList::ExtractPolarization()`. The branch `multipol-source-list` of [wsclean](https://github.com/AlecThomson/wsclean) builds against its commits, so never rebase or force-push it. |

`github` adds only:

- `.github/README.md`: this note
- `.github/workflows/sync-upstream.yml`: updates `main`, `github` and `extract-polarization` from GitLab every day

[See the full difference between `main` and `github`](https://github.com/AlecThomson/radler/compare/main...github).

`github` exists because GitHub only runs scheduled workflows from the default branch. Start new work from `main`, so that it can go upstream without these files.
