## The short version

I think "the same feature in a new context" can mean two different things, that the usual way of reusing a direction keeps only one of them, and that the network already contains the other.

When we find a direction in activation space, a steering vector or a probe, we normally add the same vector everywhere. That keeps a feature anchored to the output: push toward this answer, whatever else is going on. A feature can instead be anchored to something the network is tracking: push toward wherever that thing now points. For the second kind, adding the same vector everywhere assumes activation space is flat, that the same direction at two different states means the same thing. A recurrent network lets us test this, because it has its own map for moving directions from one state to the next. That map is the Jacobian of its state update. Nudge the state before a token, and the Jacobian says what nudge you have after it.

So I built a small model organism and asked one question. Does the network's own Jacobian carry directions between contexts without changing how much they matter to the output? "How much they matter" has a natural ruler, the Fisher metric: the squared length of a small nudge is twice the KL divergence it causes in the output distribution. If every step preserves that length, a carried steering vector has the same effect everywhere.

The argument has four steps.

1. The property exists. I can build a network by hand in which it holds to floating-point precision, and a network whose transitions are constrained to be rotations learns it from data.
2. Where it holds, it pays off. A steering vector carried by the Jacobians keeps its strength and stays attached to what the network is tracking for 50 tokens. The same vector applied unchanged keeps pushing toward the output it was first aimed at, and comes apart from the tracked thing five steps in six.
3. Carrying depends on the route. Take a vector round a loop that brings the network back to the same answer, and it can come back rotated. I saw this in 24 of the 25 trained networks I tested, whether or not they had the property.
4. An unconstrained network does not have the property, and resisted my attempt to give it one. Left alone, it forgets a nudge within a few tokens. Penalised, it moved toward the property only by making itself nearly linear, and it became fragile on the way.

The fourth step is a failed prediction. I wrote down, with thresholds, that a free network could be trained to carry directions faithfully at full accuracy. In 80 training runs it never did. I think that failure is the most useful part of this note.

| Network | Defect δ (0 = faithful) | Carried vector over 50 tokens | Noise it tolerates |
|---|---|---|---|
| Hand-built | 0 | keeps strength, follows the cube | not measured |
| Rotations, trained | 0.00005–0.034 | keeps strength, follows the cube | 0.098–0.117 |
| Tanh, trained | 0.79–0.85 | gone within a few tokens | 0.154–0.160 |
| Tanh with a penalty on δ | 0.060–0.117 | keeps neither | 0–0.076 |

Everything here is one task, networks with 32 hidden units, and five seeds per setting. Read the numbers as a description of this organism.

