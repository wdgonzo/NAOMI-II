Typed-English reading set (2026-12-22). `dev.tsv` may be looked at while changing the grammar; `heldout.tsv` was written
before any grammar change and is only scored. Both were written by the same author, so held-out means other sentences and
words, not another source; the UD treebank comparison (`scripts/check_reading.py`) is the independent check.

Columns: group, sentence, expected clause. `not ` = negated; `if A & B -> C` = general statement; Capital = must be read as
a name; `?x` = the asked-for slot. Only SUBJECT (S), OBJECT (O), INDIRECT_OBJECT (I), COMPLEMENT (C) are compared.
Stories: `stories_*.json` = sentences, question, answer (null = must abstain).

`stories_dev` was used while working, `stories_heldout` and `stories_fresh` were scored after the first round of training and
then looked at, `stories_final` was committed before anything was scored on it and has been scored once per model.
`stories_pronoun_dev` was used while working on pronouns; `stories_pronoun_heldout` was written before anything was scored on it, then
looked at. `stories_es` is Spanish  and was looked at while working.
Since 2026-12-23 the stories are scored with `scripts/check_typed.py MODEL`; `stories_final` has been scored on several models since and is no longer fresh.
