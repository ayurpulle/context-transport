*An informal research note and working hypothesis*

# The Same Vector Is Not the Same Feature

A steering vector that describes something a network is keeping track of cannot simply be reused in a new context, it has to be carried there by the network's own update. In a small recurrent network this can be done exactly, and the carried vector then keeps its strength and its meaning for as long as I measured. A network trained without constraints does not do this, and I could not train it to.

Ayur Pulle · December 2026 · 18-minute read · [Code and results](https://github.com/ayurpulle/context-transport)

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
| Fisher length | Fisher metric | how much a nudge changes the output; its square is twice the KL divergence |
| Defect δ | failure of metric compatibility | 0 if a step preserves the Fisher metric, 1 if it wipes nudges out |
| Twist round a loop | holonomy | how a carried nudge differs after a route back to the same answer |

## A cube with one marked face

Imagine a cube with one face marked. Each input to the network (a token) turns the cube a quarter turn about one of three fixed axes, in either direction. After every turn the network has to say which of six directions the marked face now points, which I will call +x, −x, +y, −y, +z and −z, with +z being up.

> An important clarification here is that we are not simply considering points inside the cube, which would give you a Euclidean space, but instead directions that the marked face points. The space spanned by these is the surface of a sphere, the same as the north pole example from earlier, and the metric the network uses is the Fisher metric, which we will see is lopsided and points in a different way at different states.

I chose this task for two reasons. The first is that every turn can be undone, so nothing in the task forces the network to forget. The second is that the answer is less than the whole story, the cube can spin about the marked face's own axis without the answer changing. That spare freedom is what makes routes matter later.

## Experimental method

Before going further, it is worth being clear about what the network actually sees, because it is not a cube. The network sees a sequence of tokens, and there are only six of them, one for each possible turn. To the network these are just six different symbols. The cube lives in my code, where I apply each turn to a real cube and record which way the marked face ends up pointing, starting with the face up. Those recordings are the correct answers. So the network is never told what a rotation is, it is given sequences of symbols and the answers that go with them, and has to work out for itself how the symbols combine.

Every network in this note has the same three parts. It has a state, which is a list of numbers that it carries from one token to the next. It has one matrix for each of the six tokens, and reading a token means multiplying the state by that token's matrix, which I will call the update. And it has a readout, a final layer that converts the state into a probability for each of the six answers. The networks differ only in what the update is allowed to be. There are three kinds, one that I write down by hand, one whose matrices are forced to be rotations, and one whose matrices are free to be anything (this last kind also squashes the result, which I will come to).

Training is the usual affair. I generate random sequences of 24 turns, the network reads them one token at a time and gives its six probabilities after every token, and it is adjusted until those match the correct answers as closely as it can manage.

Now for the measurement. With a real language model we would have to go looking for the state, usually by probing its internals. Here there is no need, since I built the network, its state and its update are right there to be read off. So I run the trained network on fresh random sequences and record every step it takes, that is, the state before a token, the token, and the state after.

A nudge is simply a small change added to the state. In the hand-built network that follows, for instance, the state with the face up is (0, 0, 1), and adding the nudge (0.01, 0, 0) tilts the face very slightly towards +x, which raises the network's probability for +x from 8.7% to 8.9%. For each recorded step I test a nudge as follows:

1. Take a small nudge to the state before the token.
2. Measure how much that nudge changes the network's output. This is its Fisher length, and it can be calculated exactly from the readout and the probabilities at that state.
3. Pass the nudge through the update, which gives the nudge after the token. This is also an exact calculation.
4. Measure how much the new nudge changes the output, at the state after the token.
5. Compare the two measurements.

If the two agree for every nudge, the step has preserved the Fisher metric. The defect δ sums up how far a step is from this. It is 0 when they always agree, and 1 when the step wipes the nudges out completely (it can go above 1 if a step stretches nudges instead). The number I report for a network is the typical (median) defect over all of its recorded steps.

One detail. A state of 32 numbers can be nudged in 32 independent directions, but the readout pays attention to only a few of them. So I only test nudges in the directions that matter for telling the six answers apart, which I find by averaging the states that belong to each answer and taking the directions that separate those six averages. This is the nearest thing to probing in the whole note.

The later tests, going round loops and steering, are built from these same ingredients.

## A network built by hand

The simplest network that solves the task can be written down by hand, with no training at all. Its state is just three numbers, the direction of the marked face, and the matrix for each turn is simply the rotation of the cube. For this network I can check everything. There are 6 states and 6 turns, so 36 possible steps, and in every one the defect is 0, that is, a nudge matters exactly as much to the output after the step as it did before. Every step preserves the Fisher metric, and that is the property this note is about.

The figure below shows one such step, number by number. The top row is the network's own computation, and the bottom row sends a nudge through the same step. The other tabs show the trained networks that come later.

{{step}}

You might think this is automatic, since rotations do not change lengths. That would be true if the Fisher metric were the ordinary Euclidean one, but it is not. With the face pointing up, a nudge along the vertical axis changes the output 1.48 times as much as a nudge of the same size sideways, so the metric is lopsided. It is preserved because each rotation turns that lopsided metric along with the state.

One check made me trust this measurement. I took the hand-built network and skewed its rotations with a fixed change of coordinates, leaving the readout alone. The network still solves the task, and its updates still preserve *some* metric, just no longer the Fisher metric. The defect jumps from 0 to 1.35. So δ can tell the difference between a network that preserves some metric and a network that preserves the Fisher metric.

## Where it works

The first network I trained has 32 numbers in its state instead of three. I forced each turn's update to be a rotation, as in the hand-built network, but left the readout unconstrained, so training could set it to anything. Nothing told the readout to respect the geometry.

It learned to anyway. The closer the network came to a perfect fit, the smaller its defect, with no sign of levelling off. Roughly, every hundredfold improvement in the fit cut the defect tenfold, over a range of a trillion to one.

{{plateau}}

I trained five copies of this network from different random starting points, and every one went through the same two stages. It first settled on a three-number solution, the same kind I built by hand, and then moved on to a five-number solution that also keeps track of which axis the face lies on. The reason is a detail of the training. I asked the network to stay slightly unsure of itself, with a little probability spread evenly over the five wrong answers, and the three-number solution cannot do that, it always gives the face opposite the answer less probability than the four side faces. That shortfall is the plateau in the figure.

At the 3,000 training steps I had planned, one of the five copies had a defect of 0.0502 against my threshold of 0.05, because it left the plateau late. Trained for 6,000 steps, all five were under, between 0.00005 and 0.034.

Then came the test I cared about most. Picture an arrow painted on the marked face. With the face pointing up, the arrow points at +x. At that moment I fitted a steering vector aimed at +x, that is, a nudge that makes the network more inclined to say +x. The network then read 50 more random turns, and the painted arrow turned with the cube. At every step I applied one of two things, either the vector carried along by the network's own updates, or the original vector left unchanged.

Now, what should the vector mean once the cube has moved? There are two reasonable answers. Seen from the room, it should still push toward +x. Seen from the cube, it should push toward wherever the painted arrow now points. At the start these are the same thing.

The figure below lets you try this yourself. For the rotation networks, over 256 random walks each, the numbers were:

- **Carried vector.** Its strength changed by at most 0.04% per token. Its effect on the output was the original effect, turned along with the cube, with a match of 0.999 to 1.000 (where 1 is a perfect match). At every step, the answer it raised most was the one the arrow pointed to.
- **Unchanged vector.** At every step, the answer it raised most was +x. That is where the arrow points only one step in six. Its match with the original effect, turned along with the cube, was 0.35.

Neither vector is wrong, they answer different questions. The unchanged vector is exactly the feature seen from the room, because the readout is a simple weighted sum, so adding the same vector always shifts the six scores in the same way. The carried vector is the feature seen from the cube, and the only thing that knows how to move it is the network's own update.

The difference is easy to miss, which is the part that worries me. The unchanged vector did not fade. On 84% of steps its strength was within a factor of 1.5 of the original, and on the rest it was 2 to 5.6 times stronger. If the feature I cared about had been the arrow, and I had only checked how hard the vector steers, I would have concluded that it still worked.

{{carry}}

## Going round a loop

Remember the walk from the north pole to the equator and back. The cube has its own version. Start with the marked face pointing up, and bring it back to pointing up by three different routes: turn about x and then undo it, make one quarter turn about the vertical axis, or make two quarter turns about the vertical axis. As far as the readout can tell, the network ends in the same state each time. The figure below plays them.

The carried vector does not end the same. It set out aimed at +x, and it comes back aimed at +x, +y and −x respectively. In the rotation network it comes back with the same strength each time.

You may object that a turn about the vertical axis obviously spins the arrow, so here is a fourth route in which nothing is spun in place. Turn about x, then about z, then about y, so that the face goes from up, to one side, to the next side along, and back up. Every turn moves the face somewhere new, and yet the vector comes back aimed at −y. This is the walk from the north pole exactly, down to the equator, a quarter of the way round, and home again.

"The same state" needs one qualification. The part of the state that the readout can see returns to within 6% of the distance between neighbouring states, in every network I tested. The rest of the state does not always return, and in the tanh networks of the next section the full state can come back as much as 57% of its own length away.

{{loops}}

None of this is an error in the carrying. It means that "the same feature in a new context" has no answer here that does not depend on the route. In the hand-built network I checked all 336,178 loops of up to 8 turns from each state, and the twist a loop applies is always nothing, a quarter turn either way, or a half turn, set by how far the loop spins the cube about its marked axis.

All four routes gave the expected answers in 24 of the 25 trained networks I tested, including networks that were nowhere near preserving the metric. So route dependence seems to come with the task, not with the property.

## What a free network does instead

The second kind of network has no constraint at all. Each turn has its own matrix, free to be anything, and after every update each number in the state is squashed to lie between −1 and 1 (by a function called tanh). This network solves the task perfectly, even on sequences of 200 tokens after being trained on sequences of 24.

It does not carry anything, though. Its defect is 0.79 to 0.85. Each of the six answers behaves like a valley, and after every step the state rolls back towards the bottom of the one it is in. A nudge is treated as an error to be corrected, its effect on the output falls by a factor of roughly 4 to 6 with every token, and a carried steering vector is gone within a few tokens.

This is a sensible thing for a network to do, because it buys robustness. I added random noise to the state at every step and found the level at which accuracy after 200 tokens drops to half. The tanh networks tolerate noise of 15 to 16% of the distance between neighbouring states at every step, whilst the rotation networks tolerate 10 to 12%. A network that preserves every nudge also preserves every error.

Then I tried to train the property into the tanh network, by adding a penalty on the defect to its training, at seven strengths, with five copies at each. My prediction, written down beforehand, was a defect under 0.05 with the task still solved.

- **No network got there.** The 35 penalised networks ended with defects between 0.060 and 0.117. One network given more than three times the training reached 0.052.
- **They got close by going straight.** Tanh is almost a straight line near zero and flattens out further away. On a scale where 1 is perfectly straight, the part these networks actually use went from 0.17–0.28 to 0.89–0.95, and the readout grew 1.9 to 4.2 times larger to make up for the smaller numbers.
- **With that route closed, they stalled.** When I stopped the readout from growing, no network got below 0.134.
- **They became fragile.** At the two strongest penalties the networks still scored 99.7 to 100% at the length they were trained on, and fell to 16 to 48% at 200 tokens, with no noise added at all.

{{runs}}

My reading of this, which I have not proven, is as follows. The flattening of tanh is what makes the valleys, it is how the network pulls its state back. But the directions that separate the six answers are the very directions a nudge lives in, so a network cannot pull its states back without also shrinking nudges. The only way out is not to flatten at all, and a network that gives up the flattening has nothing left with which to damp the small errors that build up over a long sequence. That would explain both findings at once.

As a control, I trained the same kind of network on a task where forgetting is required, one in which each token simply overwrites the answer. There the defect was 0.9999 or more in every copy, as it should be.

The four networks on the cube task, side by side:

| Network | Defect δ (0 = metric preserved) | Carried vector over 50 tokens | Noise it tolerates |
|---|---|---|---|
| Hand-built | 0 | keeps strength, follows the cube | not measured |
| Rotations, trained | 0.00005–0.034 | keeps strength, follows the cube | 9.8–11.7% |
| Tanh, trained | 0.79–0.85 | gone within a few tokens | 15.4–16.0% |
| Tanh with a penalty on δ | 0.060–0.117 | keeps neither | 0–7.6% |

## What I got wrong

**The hypothesis.** I predicted that a free network could be trained to have the property whilst still solving the task. It could only approach it, and only by all but giving up its squashing.

**The measurement.** Measuring the defect one step at a time is not enough. In the penalised networks, with a defect between 0.06 and 0.12 per step, loops of up to 8 tokens were nowhere near preserving the metric. The steering test showed the same gap. In the most heavily penalised networks, for the first 12 tokens after the vector was fitted (which stays within the length the network was trained on), the vector faded by 4.5 to 6.7% per token, against a prediction of 4.5 to 6.9% from the step by step measurement. Beyond that point its effect grew instead. Part of the reason is that the Fisher metric can only see 5 of the 32 directions in the state. A vector can slip out through the 27 it cannot see and come back in later, and when I threw away the unseen part at every step, most of the growth went away. So preserving the metric at every step only adds up over many steps if whatever the readout cannot see stays unseen. My defect does not measure that, and my penalty did not ask for it.

**The bookkeeping.** I had the code and results reviewed independently. The review found no error in the measurements, but it did find that I had chosen one group of models by a looser rule than the one I had written down, judged two criteria on fewer models than my plan named, and reported several medians as though they were ranges. Those are fixed, and the plan in the repository keeps the record. Every model was then retrained from scratch in a fresh copy of the code, and all 131 result files matched.

## What I think this means

This part is speculation, and everything above comes from one task, networks with a state of 32 numbers, and five copies per setting.

Adding the same vector in every context is the right thing to do for a feature that is tied to the output. For a feature tied to something the model is keeping track of, it is a bet that activation space is flat, and in this toy that bet fails in a way that is easy to miss, the strength looks right whilst the vector has come apart from the thing it described. So when steering is tested across contexts, I would check where the vector pushes relative to what the model is tracking, and not only how hard it pushes.

The network has its own way of carrying a vector. Where that carrying preserves the Fisher metric, "the same feature" in this second sense is well defined along a path, and only along a path.

There is also a lesson here for anyone measuring this in a larger model. Preserving the Fisher metric step by step only adds up over many steps if whatever the readout cannot see stays unseen, because otherwise a vector can slip out of sight at one step and come back into view at a later one.

Whether large trained networks look more like the rotation network or the tanh network is a question this work does not touch. The language models in use today (transformers) do not update a single state one token at a time, so what carrying even means for them has to be defined before it can be measured. My guess is that real networks do both, they let what they have finished deciding settle into valleys, and carry what they still need. The natural next toys are gated recurrent networks and selective state-space models, which have the same token by token update, plus a gate that chooses at each token between forgetting and carrying. I would be glad to be shown wrong.

## Try it

The [repository](https://github.com/ayurpulle/context-transport) has the code, every result file, the plan with the predictions I wrote down in advance, and a log of what changed and why. Everything reruns on a laptop in under an hour.
