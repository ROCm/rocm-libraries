# ADR 0040: Do not snapshot counts of recorded lists

Status:  Accepted
Defect:  none — behavior is intended

## Context

Five saved results stored a count next to the list it counted: the Solution
key count beside the complete sorted key list, the same count in the Solution
mapping test, the ProblemType mapping length beside the complete key list
recorded by the construction test, and two predicate counts beside their tag
lists. None of these counts checked anything the list did not already check.

They did make independent changes merge incorrectly. #14644 and #16107 each
added a different Solution key and each changed the count from 365 to 366. Git
kept both key-list insertions and one copy of the identical count edit, so
`develop` held 367 keys against a saved count of 366 (#16807). No conflict was
reported until downstream tests failed. While this change was in review,
#16015 and #15133 each changed the same count lines again, which is the same
hazard recurring.

## Decision

Do not record a count beside a saved list that already contains every counted
item. Drop the Solution key count, record whether `len()` agrees with `keys()`
instead of the absolute mapping length, and record predicate tags as a sorted
list that keeps duplicates.

## Consequences

Adding or removing a parameter changes only the recorded list, so two such
changes merge as independent insertions or conflict on the list itself. A
broken `__len__` is still detected, and a duplicated predicate still changes
the saved result because duplicates are kept. A count remains appropriate when
the saved result holds only a sample of a larger collection, as the
ValidParameters snapshots do; there the count is the only record of size.
