*An informal research note and working hypothesis*

# The Same Vector Is Not the Same Feature

A steering vector that describes what a network is tracking has to be carried to the next context by the network's own dynamics. In a small recurrent network this can be done exactly, and the carried vector then keeps its effect and its meaning for as long as I measured. A network trained without constraints does not have the property, and I could not train it in.

Ayur Pulle · December 2026 · 15-minute read · [Code and results](https://github.com/ayurpulle/context-transport)

## Motivation and background

A [widely held belief](https://arxiv.org/abs/2311.03658) is that neural networks represent concepts as vectors in high-dimensional spaces. The best known example comes from word embeddings: [observations](https://aclanthology.org/N13-1090/) such as vec(king) − vec(man) + vec(woman) = vec(queen). That is, in this high-dimensional space, taking the activations from king, subtracting the man vector, and adding the woman vector, will give you the vector for queen. The idea is that we can use this to ['steer'](https://arxiv.org/abs/2308.10248) the model towards some concepts more than others. It would be useful, you could imagine, if [adding a 'benevolence' vector](https://arxiv.org/abs/2312.06681) to residual stream activations gave you a purely benevolent model. Unfortunately, it is not that simple.

The first assumption we make when using steering vectors is that space is Euclidean. Adding the same vectors everywhere treats the space of concepts like a flat sheet of paper. These assume Euclidean metrics, but, in my opinion, there is no a priori reason to believe that current or future models necessarily use Euclidean representations. Thus, we turn our attention to non-Euclidean geometry.

I will keep this as a relatively high-level overview, so I will not go into the weeds of differential geometry unless necessary, but as a primer, imagine yourself at the north pole, with an arrow at your feet pointing you to the equator, along one longitudinal line. You walk to the equator, then turn and walk one quarter of the circumference of the earth at the equator. You then turn to face the north pole again and walk to the north pole. You are back where you started, you have turned, but you have never turned the arrow, and yet when you return to the north pole it is perpendicular to where it was initially. The earth is one of the simplest examples of a non-Euclidean geometry, an (almost) sphere. On curved surfaces, carrying directions from one place to another has rules and can be path dependent, any twists picked up around a loop fall under the study of holonomy. [Sevetlidis and Pavlidis](https://arxiv.org/abs/2601.21653) measured twists of this kind in deep networks, moving vectors between neighbouring patches of activations with a map they built by matching the patches up.

Ok, you may ask, this is important if you are Santa Claus, but why should interpretability researchers care? If the representation geometry of neural networks can be non-Euclidean, then steering is not as simple as adding vectors, because the *metric* is more complicated. Lengths and directions are measured differently than in flat space. The right ruler is not the one we use, but the Fisher metric.

Two recent papers make parts of this case for language models. [FishBack](https://arxiv.org/abs/2605.17231) shows that how much a nudge to the activations changes the output is governed by the Fisher metric, not by ordinary distance, and uses that to choose steering directions that disturb less. [Steering Vector Fields](https://aclanthology.org/2026.emnlp-main.2353/) shows that the direction that helps a concept changes with the current state, and learns a different direction at every point.

**What this note asks.** Whilst working through the [Nielsen notes on information geometry](https://arxiv.org/abs/1808.08271), I wondered how a neural network carries a concept direction from one context to the next, and whether it does so in a way that preserves the Fisher metric. In the papers above, the map that moves a vector from one point in activation space to another comes from outside the network: it is learned, or fitted by matching nearby activations. A recurrent network already has such a map. Each token updates its activations, and that update also says what a small change to the activations before the token turns into after it (Formally, this is the Jacobian of the update). So the network's update rule already moves vectors from one context to the next. I put my best person (Claude) on it and it did not find work that asked whether this built in map preserves the Fisher metric. That is the question here.

**Why a toy.** A real language model gives no ground truth for any of this. So I use a model organism, a task small enough that I can write the correct network by hand, know the right answer to every measurement in advance, and then see what trained networks do instead.

The words I use, and their names in geometry:

| In this note | In geometry | Meaning |
|---|---|---|
| State | a point | the network's numbers after the tokens so far |
| Context | none | the tokens read so far; another context gives another state |
| Nudge, steering vector | tangent vector | a small direction added to the state |
| Carrying | transport by the Jacobian, a connection | what a nudge before a token becomes after it |
| Ruler, Fisher length | Fisher metric | how much a nudge changes the output; its square is twice the KL divergence |
| Defect δ | failure of metric compatibility | 0 if a step preserves Fisher lengths, 1 if it wipes them out |
| Twist round a loop | holonomy | how a carried nudge differs after a route back to the same answer |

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

## A cube with one marked face

A cube has one face marked. Each token turns the cube a quarter turn about one of three fixed axes, in either direction. After every token the network reports which of six directions the marked face points.

I chose this for two reasons. The turns form a group, so every token can be undone and nothing in the task forces the network to forget. And the answer is less than the cube's full orientation: the cube can spin about the marked face's own axis without the answer changing. That spare freedom, four quarter turns, is what makes routes matter later.

The simplest network that solves the task keeps the marked face's direction as a vector in three dimensions and multiplies it by one rotation matrix per token. For that network I can check everything. There are 6 states and 6 tokens, so 36 transitions, and every one of them preserves the Fisher length of every nudge.

That is not because the Fisher ruler is the ordinary ruler in disguise. At the middle of the three readout temperatures I tested, it is 1.48 times stiffer along the marked axis than across it, and the rotations carry that lopsidedness with them.

I measure the failure to preserve length with one number, the defect δ. It is 0 when every nudge in the directions that separate the six answers keeps its Fisher length across a step, and 1 when the step wipes those directions out.

One check made me trust the measurement. I skewed the hand-built dynamics with a fixed change of coordinates and left the readout alone. The network still solves the task, and every loop still has eigenvalues of size exactly 1, so the dynamics preserve *some* ruler. They no longer preserve the one the output cares about, and δ jumps to 1.35. The measurement separates "preserves something" from "preserves what matters to the output".

## Where it works

The first trained organism has 32 hidden units. Each token's transition is constrained to be a rotation, and the readout is free. Nothing told the readout to respect the geometry.

It learned to. The defect fell as the square root of the excess training loss, across twelve orders of magnitude, with no floor.

{{plateau}}

Every seed went through the same two stages. It first sat on a plateau using the three-dimensional solution, then left it for a five-dimensional one that also tracks which axis the face lies on. Only the larger solution can fit the smoothed training labels exactly. In three dimensions the face opposite the answer always gets less probability than the four side faces, while the smoothed labels ask for the same probability on all five wrong answers. The best a three-dimensional solution can do is 0.043 nats above the floor, which is where the plateau sits.

At the 3,000 steps I had planned, one seed of five was at δ = 0.0502 against my threshold of 0.05, because it left the plateau late. At 6,000 steps all five were under, between 0.00005 and 0.034.

Then the test I cared about. Picture an arrow painted on the marked face. With the face pointing up, the arrow points at +x. I fitted a steering vector at that state, aimed at the answer "+x". The network then read 50 more random tokens, and the arrow turned with the cube. At each step I applied either the vector pushed through the Jacobians so far, or the original vector unchanged.

There are two things the vector could be asked to mean after the cube has moved. In the lab's frame: push toward +x. In the cube's frame: push toward wherever the arrow now points. At the start they are the same thing.

The figure below runs these networks in your browser. The numbers for the rotation-constrained ones, over 256 walks each:

- **Carried vector.** Its KL effect changed by at most 0.0004 per token in log terms. The change it made to the output probabilities was the original change, turned along with the cube: cosine 0.999 to 1.000. The answer it raised most was the one the arrow pointed to, at every step.
- **Unchanged vector.** The answer it raised most was +x, at every step. That is the arrow's answer one step in six. Against the original change turned with the cube, it scored 0.35.

Neither vector is wrong. A linear readout turns an unchanged vector into the same shift in the logits at every state, so it is exactly the lab-frame feature. The carried vector is the cube-frame feature, and nothing but the network's own dynamics knows how to move it.

The difference is easy to miss. The unchanged vector did not get weaker: on 84% of steps its strength was within a factor of 1.5 of the original, and on the rest it was 2 to 5.6 times stronger. If the feature I cared about was the arrow, a check of how hard the vector steers would have told me it still worked.

{{carry}}

## Going round a loop

Start with the face pointing up, and return it there by three routes: turn about x and undo it; one quarter turn about the vertical axis; two quarter turns about the vertical axis. As far as the readout can tell, the network ends in the same state each time. The figure below plays them.

The carried vector does not. Aimed at +x when it set out, it comes back aimed at +x, +y and −x. In the rotation-constrained network it comes back with the same strength each time.

A turn about the vertical axis obviously spins the arrow, so here is a fourth route with none: turn about x, then about y, then back about x. The face comes home and the vector comes back aimed at −y. Three turns that each move the face add up to a twist that leaves it where it was.

"The same state" needs one qualification. The part of the hidden state the readout can see returns to within 6% of the distance between neighbouring states in every network I tested. The other 27 coordinates do not all return: in the unpenalised tanh networks the full state comes back up to 57% of its own length away.

{{loops}}

This is not an error in the transport. "The same feature in a new context" has no answer here that is independent of the route. In the hand-built network I enumerated all 336,178 loops of up to 8 tokens from each state. The rotation a loop applies is always 0°, ±90° or 180°, set by how far the loop spins the cube about its marked axis.

All four routes gave the expected answers in 24 of 25 trained networks, including ones that were far from preserving lengths. Route-dependence seems to come with the task, not with the property.

## What a free network does instead

The second organism is a tanh network with an unconstrained matrix per token. It solves the task perfectly, including at 200 tokens after training on 24.

It does not carry anything. Its defect is 0.79 to 0.85. Each of the six answers is an attractor, and a nudge's KL effect falls by a factor of roughly 4 to 6 per token. A steering vector carried by this network's Jacobians is gone within a few tokens.

That is a sensible thing for a network to do, because it buys robustness. I added noise to the state at every step and found the level at which accuracy at 200 tokens halves. As a fraction of the distance between neighbouring states, the contracting networks tolerate 0.154 to 0.160 per step. The rotation-constrained ones tolerate 0.098 to 0.117. A network that preserves every nudge also preserves every error.

Then I tried to train the property in, with a penalty on δ at seven strengths, five seeds each. My prediction was δ under 0.05 at full accuracy.

- **No run got there.** The 35 penalised runs ended between 0.060 and 0.117. One run with more than three times the training reached 0.052.
- **They got close by becoming linear.** The mean slope of tanh at the states the network visits rose from 0.17–0.28 to 0.89–0.95, and the readout grew 1.9 to 4.2 times larger to compensate.
- **With that route closed, they stalled.** When I capped the readout's size, no run went below 0.134.
- **They became fragile.** At the two strongest penalties the networks kept 99.7 to 100% accuracy at the training length and fell to 16 to 48% at 200 tokens, with no noise added.

{{runs}}

My reading, which I have not proven: a tanh unit's slope depends on the state, and one matrix per token has to serve six states with six different patterns of saturation. The only way to make that uniform is to stop saturating. That would tie the two findings together. Saturation is what makes the six states attracting, and the directions that separate the states are the same directions a nudge lives in. A network cannot use saturation to pull its states back without also shrinking nudges, and one that gives saturation up has nothing left to damp the small errors its loops make.

As a control I trained the same network on a task where tokens overwrite the state. There, forgetting is required, and δ on the overwriting tokens was 0.9999 or more in every seed.

## What I got wrong

**The hypothesis.** I predicted a free network could reach the property at full accuracy. It approached it only as a linear limit.

**The measurement.** A per-step defect is not enough on its own. In the penalised networks, with δ between 0.06 and 0.12 per step, loops of up to 8 tokens were far from preserving lengths. The steering test showed the same gap. In the most heavily penalised networks, for the 12 tokens after the vector was fitted, which stay inside the training length, its decay matched what the per-step measurement predicted: −0.046 to −0.069 per token against −0.046 to −0.071. Beyond that, the effect grew instead. Part of the reason is that the Fisher ruler sees only 5 of the 32 dimensions. A vector can leave through the 27 it cannot see and come back later. When I dropped the unseen part at every step, most of the growth went away. So preserving lengths step by step adds up over many steps only under a second condition: directions the readout cannot see must stay unseen, which means every Jacobian has to map the readout's blind subspace into itself. My defect does not measure that and my penalty did not ask for it.

**The bookkeeping.** An independent review of the code found no error in the measurements. It did find that I had picked one group of models by a looser rule than the one I had written down, judged two criteria on fewer models than the plan named, and reported several medians as if they were ranges. Those are fixed, and the plan in the repository keeps the record. Every model was then retrained from nothing in a fresh copy, and all 131 result files matched.

## What I think this means

This part is speculation.

Adding the same vector in every context is right for a feature anchored to the output. For a feature anchored to something the model is tracking, it is a bet that activation space is flat. In this organism that bet fails in a way that is easy to miss: the strength looks right and the vector has come apart from the thing it described. When steering is evaluated across contexts, I would check where it pushes relative to what the model is tracking, not only how hard.

The network has its own way of carrying a direction. Where that carrying preserves the Fisher ruler, "the same feature" in the second sense is well defined along a path, and only along a path.

Whether large trained networks look more like the rotation-constrained organism or the contracting one is a question this work does not touch. A transformer has no state-update Jacobian between positions at the same layer, so its transport has to be defined before it can be measured. My guess is that real networks do both: contract on what they have finished deciding, and carry what they still need. Gated recurrent networks and selective state-space models are the obvious next organisms. They have the same explicit state-to-state Jacobian, and a gate that chooses, token by token, between forgetting and carrying. I would like to be shown wrong.

## Try it

The [repository](https://github.com/ayurpulle/context-transport) has the code, every result file, the plan with its frozen predictions, and the log of what changed and why. Everything reruns on a laptop in under an hour.
