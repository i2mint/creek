# About this build

This documentation was built on **2026-12-29 19:04 UTC** from commit ed82f84 on branch master, for **creek 0.1.41** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.1.41) is behind the latest release on PyPI (0.1.42): `pip install creek` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | ed82f8428a6ad6d2e356fd86aec624adc47824a6 |
| Branch              | master                                   |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/creek          |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/creek                                                                  |
| Run          | 52592103793                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | ed82f8428a6ad6d2e356fd86aec624adc47824a6 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.36  |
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

Latest release: 0.1.42, newer than the documented version (0.1.41).

## Reproduce

```bash
git clone https://github.com/i2mint/creek && cd creek
git checkout ed82f8428a6ad6d2e356fd86aec624adc47824a6
pip install "epythet==0.2.36"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
