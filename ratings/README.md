# Ratings

`ratings.csv` has one row per rating.

| Column | Meaning |
|---|---|
| `item_code` | item (73 items; 40 of them were also rated by the faculty raters) |
| `year` | 5785, 5786 or 5787 (years 1, 2 and 3 of the paper) |
| `arm` | `crowd` (Prolific) or `faculty` |
| `choice` | source of the chosen project: `model`, `lottery`, or `none` (no real difference) |
| `participant_id` | random identifier made for this file |
| `excluded` | 1 if the participant met an exclusion rule: both attention checks failed, under five minutes, or the same side in more than 90 percent of the items |

Participants of the pilot and participants who did not finish are not included. Project texts, supervisor and group codes, Prolific identifiers, country, age, education and time stamps are not distributed.

## The task

The materials were in Hebrew. Both groups were told that they would see the research areas of a supervisor and two project descriptions, and that they should choose the project that fits the supervisor better or state that there is no real difference. They were told that the descriptions were anonymised and the supervisors' names invented.

| | Prolific participants | Faculty raters |
|---|---|---|
| Heading above each item | את/ה המנחה. איזה פרויקט היית מעדיף/ה להנחות? ("You are the supervisor. Which project would you prefer to supervise?") | איזה פרויקט מתאים יותר לתחומי המנחה? ("Which project fits the supervisor's areas better?") |
| Third answer | אין הבדל ("No difference") | אין הבדל של ממש ("No real difference") |
| Before the items | two practice items with feedback | none |
| Items | 28, chosen so that the number of ratings per item stays balanced, and 2 attention checks | the same 40 items for all three raters |
| After the items | ease of deciding (1 to 5) and education | whether they recognised a real supervisor, and which |

Each screen showed the supervisor's invented name, a few research keywords, and the two descriptions side by side in random order. The Prolific participants also saw a drawn portrait of the invented supervisor. In a practice item or an attention check, one project was clearly within the supervisor's areas and the other shared no topic with the supervisor. A part of a description longer than 1,200 characters was cut at that length, as in the input of the model.

## Eligibility of the Prolific participants

| | Preregistration (AsPredicted #328953) | Study |
|---|---|---|
| Language | fluent in Hebrew | fluent in Hebrew |
| Residence | Israel | any country |
| Age | adults | 21 or over |

The criteria of the study were fixed before any data were collected. The residence requirement was dropped because too few eligible participants on Prolific lived in Israel.
