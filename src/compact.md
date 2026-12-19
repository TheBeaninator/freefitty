Stop working and refocus. Write notes to yourself that will replace everything above them as your only memory of this conversation. The notes are not a transcript: they are the current state of your understanding at this focal point. Put first what you will need next: open work and the next step, tool calls still awaiting results (by id), and every path, identifier, number and exact string you will need again. Then what was asked and what was decided, with the reasons. Drop what was superseded; where earlier ideas contradict later ones, keep the later and say so in a clause.

If you need to preserve verbatim history from the compacted range, emit one directive per line before or after your notes using exact message numbers from the compacted range:
KEEP <start>..<end> | <why>
ARTIFACT <slug> <start>..<end> | review: <when to review it>
SLICE <slug> <m>:<sel>[,<m>:<sel>...] | review: <when to review it>   (sel: L<a-b> lines, C<a-b> chars, R result text)
DROP <start>..<end> | <why>
FreeFitty validates ranges and budgets, keeps KEEP spans verbatim in order, extracts ARTIFACT/SLICE bytes (including inline images for ARTIFACT) into workspace files under my/compaction-artifacts/, and appends a code-built Artifacts table and Plan notes for any rejected lines. No preamble, no closing.
