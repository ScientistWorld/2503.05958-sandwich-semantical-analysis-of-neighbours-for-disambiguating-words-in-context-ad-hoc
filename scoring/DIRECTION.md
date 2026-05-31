# Direction

Research should stay within lexical-semantic WSD: selecting senses from a fixed inventory using sentence context and semantic resource information.

Valid improvements include better semantic neighborhoods, better separability rules, stronger cross-encoders, improved class scoring, or additional training data that preserves the same train/eval split boundary.

Out-of-scope shortcuts include hardcoding labels, using eval examples for training, replacing WSD with open-ended generation without candidate scoring, or changing the task into a different sense inventory without adding a separate evaluation group.
