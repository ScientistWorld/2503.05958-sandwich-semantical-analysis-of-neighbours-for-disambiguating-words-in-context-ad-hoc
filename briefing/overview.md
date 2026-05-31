# Overview

SANDWiCH is a word sense disambiguation framework that uses a semantic network to group candidate senses with their nearby concepts, then discriminates among those sense clusters rather than isolated glosses. The paper reports state-of-the-art English and multilingual WSD results, plus a parameter-efficiency claim relative to larger prior systems.

This workspace implements the core English claim on an accessible WordNet-based benchmark: a most-frequent-sense baseline and a SANDWiCH-style method are trained and evaluated through reusable scripts, with metrics written to `scoring/scores.json`.
