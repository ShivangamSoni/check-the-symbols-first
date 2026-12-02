# Annotation guideline (version 1, 2026-11-28)

You will see one meme at a time: a picture with text in it. Answer six short questions about it.
Judge only what you see. There are no right answers; we want your own reading.
Work at a steady pace (about 15–20 seconds per meme). If a meme upsets you or you cannot judge it, press **Skip**.

## The six questions

| Field | Options | What to judge |
|---|---|---|
| **Caption feeling** | negative / neutral / positive / no caption | The feeling the **words** express when read **literally**, ignoring the picture. Choose *no caption* if the meme has no words. |
| **Picture feeling** | negative / neutral / positive / text only | The feeling the **picture** shows, ignoring the words. Choose *text only* when there is no picture beyond text (for example a screenshot of a tweet). |
| **Overall feeling** | negative / neutral / positive | The feeling the meme **as a whole** conveys to a typical reader. |
| **Sarcastic** | yes / no | The meme says the opposite of what it means, or mocks by pretending. |
| **Funny** | yes / no | The meme is **meant** to be funny (even if you do not find it funny). |
| **Confidence** | 1 / 2 / 3 | How sure you are about **Overall feeling** (1 = guessing, 3 = sure). |

## Examples

(Removed from this release: the examples quote captions from the training split of Memotion 1.)

## Rules

1. Do not look up the meme, its source or any labels. Do not discuss memes with the other annotator until both of you have finished.
2. Label in sessions of at most 100 memes, with a break between sessions. The tool reminds you.
3. If you notice you made a mistake, press **Undo last** right away; it re-opens the previous meme.
4. Captions and pictures are judged **separately** from each other; "Overall" is where you combine them.

## Task 2 (error typology) — opens only after Task 1 is finished

You will see 40 memes together with one label (humour, sarcasm, offensive or motivational), the dataset's gold answer for that label, and a model's wrong answer. Pick the **main reason** the case is hard:

| Type | Meaning |
|---|---|
| affect_in_picture | The cue for the label is only in the picture, not in the words. |
| needs_context | Understanding needs world knowledge: a person, event, film, or the usual meaning of a meme template. |
| text_unreadable | The text is hard to read, cut off, very small or not in English. |
| gold_questionable | You disagree with the dataset's gold answer. |
| ambiguous | Both answers are defensible. |
| other | None of the above (add a short note). |

Also say whether you **agree with the gold answer** (yes / no / unsure).
