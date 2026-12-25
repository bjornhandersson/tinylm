# Lesson 1.6: a tiny network learns XOR.
#
# The chain, all of Chapter 1 in one line: knobs -> output -> loss -> gradient -> nudge, again and again.
# - The knobs are the network's 17 weights and biases from lesson 1.5. They are the model's parameters: everything
#   it "knows" is in those 17 numbers. At the end of this file you have a trained 17-parameter model.
# - The output is the network's answer for each of the four XOR inputs (lesson 1.5's forward pass).
# - The loss is how wrong those four answers are, as one number (the mean squared error of lesson 1.4).
# - backward() gives every knob its gradient (lesson 1.3), and each knob is nudged a little against it (1.4).
# Every step nudges all 17 knobs at once, each by its own amount. Not one knob, then the next: all of them.
#
# The inputs and answers are -1 and 1, as in lesson 1.5.
from tinylm.nn import MLP, XOR


def loss(net):
    # The mean squared error over the four XOR inputs: how far each answer is from what XOR wants, squared,
    # averaged. Returns the loss and the four answers. A perfect network has loss 0. A network that answers 0
    # everywhere ("I don't know") has loss exactly 1, because every miss is 1 and 1 squared is 1.
    total, outs = 0, []
    for xs, want in XOR:
        y = net(xs)
        d = y - want
        total = total + d * d
        outs.append(y)
    return total * (1 / len(XOR)), outs


def train(net, lr, steps):
    # Gradient descent on every knob of the network, the loop of lesson 1.4. Returns one row per step, taken
    # before that step's nudge: the step, the loss, the four answers, all knob values and all their gradients.
    # The last row is the trained network (no nudge after it). The pictures and watch_xor.py replay these rows.
    params = net.parameters()
    history = []
    for step in range(steps + 1):
        L, outs = loss(net)  # a fresh graph every step, built on the same knobs
        for p in params:
            p.grad = 0.0  # zero every grad first: backward() adds with +=, and the knobs live for the whole run
        L.backward()
        history.append(dict(step=step, loss=L.data, outs=[y.data for y in outs],
                            knobs=[p.data for p in params], grads=[p.grad for p in params]))
        if step == steps:
            break
        for p in params:
            p.data -= lr * p.grad  # all of them, every step, each against its own gradient
    return history


def answer(y):
    # The sign of an answer, for the tables: + or -, or ? when it is too close to 0 to call.
    return "?" if abs(y) < 0.1 else ("+" if y > 0 else "-")


def right(outs):
    # How many of the four answers have the sign XOR wants (and are not too close to 0 to call).
    return sum(1 for y, (_, want) in zip(outs, XOR) if answer(y) == ("+" if want > 0 else "-"))


def show(history, steps):
    print(f"   {'step':>5}  {'loss':>7}   " + "  ".join(f"{f'({a:+g},{b:+g})':>9}" for (a, b), _ in XOR) + "  right")
    print(f"   {'':>5}  {'':>7}   " + "  ".join(f"{f'wants {w:+g}':>9}" for _, w in XOR))
    for row in history:
        if row["step"] in steps:
            print(f"   {row['step']:5d}  {row['loss']:7.4f}   "
                  + "  ".join(f"{y:+8.3f}{answer(y)}" for y in row["outs"]) + f"  {right(row['outs'])} of 4")


LR, STEPS = 0.1, 500

if __name__ == "__main__":
    # 1. One neuron can't. MLP([2, 1]) is a single neuron with 3 knobs, trained exactly the same way. Lesson 1.5
    #    said one neuron draws one line, and no line splits the XOR corners. So what does training do with it?
    one = MLP([2, 1])
    hist_one = train(one, LR, STEPS)
    print(f"1. One neuron (3 knobs), learning rate {LR}, {STEPS} steps:")
    show(hist_one, {0, 10, 50, 100, 500})
    print("   (+ or - is the answer's sign; ? means too close to 0 to call, under 0.1 either way)")
    w1, w2, b = hist_one[-1]["knobs"]
    print(f"   its knobs at the end: w1 = {w1:.4f}, w2 = {w2:.4f}, b = {b:.4f}")
    print("   It gives up. Whatever line it draws, at least one corner is wrong (step 10: three right, (+1,+1)")
    print("   badly wrong), and no line gets the loss below 1. Training settles on the plainest way to 1: answer 0")
    print("   everywhere. Every miss is then exactly 1, and the loss is exactly 1: the \"I don't know\" loss.")
    assert abs(hist_one[-1]["loss"] - 1) < 1e-3 and max(abs(y) for y in hist_one[-1]["outs"]) < 0.01

    # 2. The 2-4-1 network of lesson 1.5 (seed 0, the same 17 knobs), trained the same way.
    net = MLP([2, 4, 1])
    params = net.parameters()
    hist = train(net, LR, STEPS)
    print(f"\n2. The 2-4-1 network ({len(params)} knobs), the same learning rate and steps:")
    show(hist, {0, 50, 100, 115, 125, 130, 150, 200, 500})
    assert right(hist[-1]["outs"]) == 4 and hist[-1]["loss"] < 0.01

    # 3. All 17 at once. Step 0's gradients, the nudge each knob gets (-learning rate × gradient), and where each
    #    knob ends up. Every knob moves at every step, each by its own amount.
    start, after, end = hist[0], hist[1], hist[-1]
    print(f"\n3. Every knob, every step. Step 0 -> step 1, and the end (step {STEPS}):")
    print(f"   {'knob':>6}  {'step 0':>8}  {'gradient':>9}  {'nudge':>9}  {'step 1':>8}  {'end':>8}")
    for i, p in enumerate(params):
        nudge = -LR * start["grads"][i]
        print(f"   {p.label:>6}  {start['knobs'][i]:8.4f}  {start['grads'][i]:9.5f}  {nudge:+9.5f}"
              f"  {after['knobs'][i]:8.4f}  {end['knobs'][i]:8.4f}")
        assert after["knobs"][i] == start["knobs"][i] + nudge and nudge != 0  # each knob moved by its own nudge
    print(f"   loss: {start['loss']:.4f} at step 0, {after['loss']:.4f} after one nudge of all 17, "
          f"{end['loss']:.4f} at the end")

    # 4. Why a hidden layer works. Each hidden neuron still draws just one line (lesson 1.5). But the output
    #    neuron reads all four of their answers, and adds them up with its own weights. Four lines, combined,
    #    can fence off two opposite corners, which one line can't.
    hidden = net.layers[0].neurons
    H = [[n([a, c]).data for (a, c), _ in XOR] for n in hidden]  # H[j][k]: hidden neuron j at corner k
    print("\n4. What each hidden neuron learned: its answer at each corner, after training")
    print(f"   {'':>4}  " + "  ".join(f"{f'({a:+g},{c:+g})':>8}" for (a, c), _ in XOR)
          + "   its line: w1·x1 + w2·x2 + b = 0")
    for j, n in enumerate(hidden):
        hw1, hw2, hb = (p.data for p in n.parameters())
        print(f"   h{j + 1:<3}  " + "  ".join(f"{h:+8.2f}" for h in H[j])
              + f"   {hw1:+.2f}·x1 {hw2:+.2f}·x2 {hb:+.2f}")
    yw = [p.data for p in net.layers[1].neurons[0].parameters()]
    print(f"   y = tanh({yw[0]:+.2f}·h1 {yw[1]:+.2f}·h2 {yw[2]:+.2f}·h3 {yw[3]:+.2f}·h4 {yw[4]:+.2f})")
    print("\n   What y adds up at each corner: each hidden answer times its weight in y, plus y's bias")
    print(f"   {'corner':>8}  " + "  ".join(f"{f'h{j + 1} part':>8}" for j in range(4))
          + f"  {'bias':>6}  {'sum':>6}  {'y':>6}  wants")
    for k, ((a, c), want) in enumerate(XOR):
        parts = [yw[j] * H[j][k] for j in range(4)]
        total = sum(parts) + yw[4]
        print(f"   {f'({a:+g},{c:+g})':>8}  " + "  ".join(f"{t:+8.2f}" for t in parts)
              + f"  {yw[4]:+6.2f}  {total:+6.2f}  {end['outs'][k]:+6.2f}  {want:+g}")
    print("   - h1, h2 and h3 are each high (+) at one corner only: h2 at (-1,+1) and h3 at (+1,-1), the two corners")
    print("     XOR wants +1, and y gives them big + weights. h1 is high at (+1,+1), and y gives it a - weight, so")
    print("     its part there is -0.86 instead of about +1.2 at the other corners. Were h1 low at (+1,+1) too, that")
    print("     corner's sum would be about +0.2: the wrong sign.")
    print("   - At (-1,-1) no hidden neuron is high. y is negative there because h2 and h3 are both low, and their")
    print("     big weights pull the sum down past h1's part and the bias.")
    print("   - h4's weight in y is near 0: y barely uses it. This network needed only three of its four hidden")
    print("     neurons (try it: uv run tools/watch_xor.py --hidden 3).")
    for j in range(3):
        assert sum(h > 0 for h in H[j]) == 1  # each of h1, h2, h3 is high at exactly one corner
    assert [H[j].index(max(H[j])) for j in range(3)] == [3, 1, 2]  # h1 at (+1,+1), h2 at (-1,+1), h3 at (+1,-1)
    sum_11 = sum(yw[j] * H[j][3] for j in range(4)) + yw[4]
    assert sum_11 < 0 < sum_11 - yw[0] * H[0][3] + yw[0] * H[0][0]  # with h1 as low as at (-1,-1): wrong sign
    assert all(h < 0 for h in (H[0][0], H[1][0], H[2][0])) and abs(yw[3]) < 0.1

    # 5. Reading the loss curve: a slow start, a sudden drop, a long tail.
    first = {t: next(r["step"] for r in hist if r["loss"] < t) for t in (0.95, 0.1, 0.01)}
    signs = next(r["step"] for r in hist if right(r["outs"]) == 4)

    def size(row):
        # How big the gradients are, all 17 together: the square root of the sum of their squares.
        return sum(g * g for g in row["grads"]) ** 0.5

    print("\n5. The loss curve, read:")
    print(f"   - slow start: steps 0 to about {first[0.95]}, the loss creeps from {hist[0]['loss']:.2f} to 0.95 and no")
    print(f"     corner flips. The gradients are small here (size {size(hist[50]):.2f} at step 50, against"
          f" {size(hist[125]):.2f} at step 125),")
    print("     and a small gradient means a small nudge: a flat stretch of loss is a stretch of small gradients.")
    print(f"   - the drop: by step {first[0.1]} it is below 0.1. All four answers are clearly right from step"
          f" {signs} on.")
    print(f"   - the long tail: below 0.01 only at step {first[0.01]}. Each answer is already right, and tanh only")
    print("     creeps towards ±1, so every step gains a little less.")
    print(f"   Same loss, different failure: at step 100 the network's loss is {hist[100]['loss']:.2f},")
    print(f"   close to the one neuron's {hist_one[-1]['loss']:.2f}. But the one neuron answers 0 everywhere, while")
    print(f"   the network has {right(hist[100]['outs'])} of 4 right and one badly wrong. One number can't tell"
          " you which.")
    # The check, from the real run: the words above hold for every step.
    assert all(right(r["outs"]) == 3 for r in hist[: first[0.95]])  # no corner flips during the slow start
    assert all(right(r["outs"]) == 4 for r in hist[signs:])  # and once all four are right, they stay right
    assert size(hist[50]) < size(hist[125]) / 5
    wrong = [y for y, (_, want) in zip(hist[100]["outs"], XOR) if y * want < 0]
    assert len(wrong) == 1 and abs(wrong[0]) > 0.9  # one badly wrong
