# Privacy: what is kept, and what this may be used for

There is no face recognition, but following someone from camera to camera by how they look is still tracking a person.
Treat everything here as personal data.

## Purpose
Finding where one specific person or vehicle is now, after an incident, with an operator deciding each step. Not for watching
people in general, counting or profiling them, or identifying who they are. The software cannot enforce this; whoever runs it has to.

## What is stored

| What | Where | How long |
|---|---|---|
| Pictures of tracked people and vehicles | Memory only | `retention.crops_minutes` after they were last seen (60 by default), 5,000 at most. Kept while their case is open or their alert is waiting. Gone when the program stops |
| Look vectors, positions, tracks, vehicle types | Memory only | 15 minutes after the track ends, or with its case. Gone when the program stops |
| Who was followed, when, and who decided | `audit.log` | Forever, unless `retention.audit_days` is set. Then older entries are deleted at the start and every hour |
| Video | Not stored | |
| Only with `check_footage.py`: pictures of people, look vectors, your answers | The `check` folder beside the videos | Until you delete it. Do so when you are done |

The audit log has no pictures or names, but it does show movements between cameras. It is kept by default because it is what
answers a complaint; decide on a limit before real use.

The predictor (`predict.py`) can learn from confirmed trips: two cameras, seconds, direction and way of travelling, no name, date or
picture. Whoever uses it decides where they are kept. A camera with only one or two trips may still give one person's trip away.

## Who can see it
Anyone who can use the computer it runs on. There is no login yet, nothing is encrypted, and nobody else can connect
(see "Remote access" in [system.md](system.md)).

## What leaves the machine
Nothing, unless you ask for it: `map_tiles` loads street maps from the address you give, which tells that server roughly where
the cameras are. The demo turns this on, for a public square. Setting up downloads models and test data.

Witness words, if something calls `witness.py`: the typed sentence goes to Anthropic, nothing else does. It is off by default. Leave out
names, phone numbers and number plates.

## Before using real cameras
None of this has been reviewed by a lawyer, and it must be before any pilot. In India that means the Digital Personal Data
Protection Act 2023 at least. Settle beforehand: the legal basis, who may operate it, the limits above, signs for the public,
and how someone asks what is held about them.
