# Checking it on your own cameras

`python check_footage.py C:/my_videos` tells you how well following works on film that nobody has labelled.

## How to use it
1. Put one video per camera in a folder. They must be recorded **at the same time**. 5 to 10 minutes is better than 1.
2. Run the command. It makes a `cameras.json` if there is none, and runs the system over the film.
3. A page opens with about 60 questions, 10 to 15 minutes. You can stop and go on later. Four kinds:
   - one person and eight others: click everyone who is the same person (20 people);
   - the same for vehicles (10);
   - one number from start to end: click the pictures that show somebody else (10 people, 10 vehicles);
   - whole pictures with the system's boxes: click whoever it missed, and boxes that are wrong or double (3 a camera).

   The page never shows which matches the system made, so its opinion cannot steer yours.
4. Read the advice. It is also in `check/report.txt`, beside the videos.

Everything stays on the computer. The `check` folder holds pictures of people: delete it when you are done.
Vehicles are never followed by itself, so for them it only checks the questions it would ask.

## What it says, and how far to trust it
| Line | Trust it? |
|---|---|
| Followed by itself, right | Yes. The range is wide with few people: more people or longer film makes it narrower |
| Same number in two mapped cameras, right | Yes |
| Asked you, and it was them | Yes, roughly |
| One number stayed on one person | Yes, a little too strict: see below |
| People and vehicles it found in whole pictures | Yes, for the pictures you checked. Three a camera is few, so look at the pictures it did badly on |
| Seen again, and it noticed or asked | **Only as "at best".** You see eight pictures a person, so whoever it missed among the others stays hidden |
| These cameras show the same place | Yes when it appears: it comes from your own clicks. It does not always appear: on four sites where cameras overlap, in 30 of 40 draws |
| Somebody else in view looked even more like them | Yes, as a reason to doubt that follow |
| People whose number broke in two | A hint only. It was not compared with labels |

"Can be trusted" needs about 35 people it followed by itself, all of them right. That takes long film and `--people 80`.

## Does it work? The test
On four sites the truth is known. There the truth answered the questions, in place of a person, for ten different draws of
people, and the score was set beside the score from everybody. `python eval/prove_footage.py`.

| Site | Automatic follows, truth | From 20 people | Truth inside the stated range |
|---|---|---|---|
| WILDTRACK, first clip | 91% of 11 | 98% | 9 of 9 draws |
| WILDTRACK, second clip | 79% of 33 | 86% | 10 of 10 |
| EPFL lab | 73% of 11 | 79% | 7 of 7 |
| EPFL terrace | 100% of 23 | 100% | 10 of 10 |

So the middle figure is a few points too kind, and the range is honest. The ranges are wide, often 40% to
100% for 20 people, so lying inside one is not a hard test. The other lines, all sites together: same number in two cameras 18 of 20, asked and right 36 of 37, noticed again 35 of 40 (middle
figure 9 to 23 points too high).

The truth only names some of the tracks: WILDTRACK labels the middle of the square, EPFL one picture a second. A track counts
when at least 20% of its boxes lie on a labelled person, and 70% of those on the same one. With 40% in place of 20% the result
is the same. Two draws of the same site share people, so "9 of 10" is not ten separate proofs.

**One number, one person** was tested on WILDTRACK: the labels say who is under the box, and stand in for a person who sees eight
pictures of a track of 4 s or longer. "Stayed" means that fewer than 2 sightings, or under 10%, were somebody else.

| Clip | Tracks | Stayed on one person | Eight pictures say | Truth inside the range from 10 tracks |
|---|---|---|---|---|
| First, mapped | 145 | 72% | 57% | 74% of 200 draws |
| Second, mapped | 149 | 74% | 68% | 96% |
| First, without the map | 126 | 30% | 23% | 88% |
| Second, without the map | 117 | 27% | 21% | 98% |

The vehicle questions could not be tested like this: we have no film of one place from several cameras with vehicle labels.

Things that were tried and dropped, because the labels showed them to be wrong:
- **A share of people "noticed again".** On the lab site it said 72% where the truth was 18%. Choosing the pictures by lot
  brought that to 41%, still too high, so it is only given as "at best".
- **Showing the system's best looking links.** They are right more often than the rest. The pictures now go by lot.
- **Finding overlapping cameras by looks alone.** It fired about as often on two different moments as on the same one.
- **The EPFL underpass as a test site.** Its labels do not lie on the people at any time shift.

## What it found out about the system
- **Cameras that show the same place must be mapped.** Without `ground_points` the system takes them to be a walk apart. It then
  rules out somebody who is in both at once, however alike they look. WILDTRACK without its map: 0 of 64 (first clip) and 0 of
  51 (second) were linked by itself, and it asked about 1. 58 of the 59 pairs it should have made were in view at the same moment.
- **Lookalikes cause the wrong follows.** When nobody else in view looked more like the marked person, 36 of 36 automatic follows
  on the four sites were right. When somebody did, 22 of 33.

- **In a crowd, a number on an unmapped camera rarely stays on one person**: 27 to 30%, against 72 to 74% with the map.

## MEVA, which has no labels
Four cameras, 85 s. The questions were answered by Claude (an AI model) looking at the pictures, not by a person who was there,
and not blind: what the system had linked was on the screen before.
17 of 25 people could be judged. 3 of 4 automatic follows were right, 6 of 9 questions were about the right person, and it
noticed at best 6 of 15 reappearances. It named the one wrong follow, two road workers in the same vest and helmet, as a
lookalike. Three of the four cameras show most people too small to recognise.
The first version of the check missed two faults that were known from before: a car without a box, and a number that moved to
somebody else. The last two kinds of question were added for them, and on a new run they find such faults. Again answered by Claude:
- **2 of 8 people numbers moved to somebody else**, one from a black coat to a white jumper. 10 of 10 vehicle numbers stayed.
- **It found 18 of 22 people and 24 of 68 vehicles** in four whole pictures. Nearly all the missed vehicles are parked cars less than 64
  pixels tall, which the system leaves out. It also drew 5 wrong or double boxes: a trailer house, and second boxes on one vehicle.
