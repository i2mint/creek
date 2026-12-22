# About this build

This documentation was built on **2026-12-22 06:03 UTC** from commit 1faf745 on branch master, for **creek 0.1.39** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.1.39) is behind the latest release on PyPI (0.1.40): `pip install creek` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 1faf745da55dc6cbb475839f9ea4924ac704f3d2 |
| Branch              | master                                   |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/creek          |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/creek                                                                  |
| Run          | 50986187798                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | 1faf745da55dc6cbb475839f9ea4924ac704f3d2 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.26  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                             |
|---------------|-----------------------------|
| theme         | auto (Sphinx theme shibuya) |
| accent        | #006e57                     |
| api_generator | autosummary                 |
| ignore        | tests/, scrap/, examples/   |
| agent_outputs | true                        |
| aggregates    | md                          |
| ai_artifacts  | true                        |

## Package on PyPI

Latest release: 0.1.40, newer than the documented version (0.1.39).

## Reproduce

```bash
git clone https://github.com/i2mint/creek && cd creek
git checkout 1faf745da55dc6cbb475839f9ea4924ac704f3d2
pip install "epythet==0.2.26"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
