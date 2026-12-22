# About this build

This documentation was built on **2026-12-22 21:39 UTC** from commit 969b75c on branch master, for **creek 0.1.40** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 969b75c9ed1d8ca6682b2959e97d697260f3be3a |
| Branch              | master                                   |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/creek          |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/creek                                                                  |
| Run          | 51176427658                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | 969b75c9ed1d8ca6682b2959e97d697260f3be3a (in the history of the built commit) |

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

Latest release: 0.1.40, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/i2mint/creek && cd creek
git checkout 969b75c9ed1d8ca6682b2959e97d697260f3be3a
pip install "epythet==0.2.26"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
