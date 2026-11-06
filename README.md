# SANDWiCH: Semantical Analysis of Neighbours for Disambiguating Words in Context ad Hoc

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2503.05958"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2503.05958-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2503.05958](https://arxiv.org/abs/2503.05958) |
|:---|:---|

## Summary

SANDWiCH is a word sense disambiguation framework that uses a semantic network to group candidate senses with their nearby concepts, then discriminates among those sense clusters rather than isolated glosses. The paper reports state-of-the-art English and multilingual WSD results, plus a parameter-efficiency claim relative to larger prior systems.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.6-sol-xhigh` | +93.8 |
| `gpt-5.5-xhigh` | -47.4 |
| `gpt-5.6-luna-xhigh` | -58.1 |
| `gpt-5.6-terra-xhigh` | -201.2 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2503.05958 --mode innovate --agent claude-code
sw evaluate 2503.05958
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

