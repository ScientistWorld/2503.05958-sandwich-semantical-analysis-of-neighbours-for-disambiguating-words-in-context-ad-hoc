# Overview

English all-words word sense disambiguation with a fixed WordNet 3.0 sense
inventory. Systems train on SemCor and are scored on held-out documents of
the standard Senseval/SemEval all-words benchmarks and on the harder rare-
sense and hard-case sets of Maru et al. (2022). The reference system is a
reproduction of SANDWiCH (Guzman-Olivares, Quijano-Sanchez and Liberatore,
2025), which classifies clusters of related senses in a sense-separable
semantic graph; see `briefing/method.md`. The problem and the scoring are in
`briefing/problem.md` and `briefing/evaluation.md`.
