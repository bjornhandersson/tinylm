# Lesson 1.5: a neuron, a layer, a network.
#
# Where we are on the map: lesson 1.4 turned two knobs, w and b, in a line y = w·x + b. A neuron is the same kind of
# thing with one more step. It takes a weighted sum of its inputs plus a bias (a line, or a flat plane with two
# inputs), then squashes the result with tanh into the range -1 to 1. Many neurons reading the same inputs make a
# layer, and layers feeding each other make a network. All of it is Values in a graph, so lesson 1.3's backward()
# gets every knob's gradient with no new rules. No training here: that is lesson 1.6, on this very network.
#
# The inputs and the answers are -1 and 1, not 0 and 1: tanh's outputs run from -1 to 1, so answers of ±1 sit at
# its two ends, and inputs centred on 0 keep everything symmetric.
import random

from tinylm.derivative import slope
from tinylm.value import Value, walk


class Neuron:
    def __init__(self, n_in, rng, name):
        # One weight per input and one bias: the neuron's knobs. They start random, between -1 and 1. rng is a
        # random.Random with a fixed seed, passed down by MLP, so the same network comes out every time.
        self.w = [Value(rng.uniform(-1, 1), label=f"{name}.w{i + 1}") for i in range(n_in)]
        self.b = Value(rng.uniform(-1, 1), label=f"{name}.b")
        self.name = name

    def __call__(self, xs):
        # The weighted sum plus the bias, then the squash. The sum starts at b, so there is no extra 0 in the graph.
        total = sum((w * x for w, x in zip(self.w, xs)), self.b)
        out = total.tanh()
        out.label = self.name
        return out

    def parameters(self):
        return self.w + [self.b]


class Layer:
    def __init__(self, n_in, rng, names):
        # One neuron per name, all reading the same n_in inputs.
        self.neurons = [Neuron(n_in, rng, name) for name in names]

    def __call__(self, xs):
        return [n(xs) for n in self.neurons]

    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]


class MLP:
    def __init__(self, sizes, seed=0):
        # sizes = [2, 4, 1]: 2 inputs, a layer of 4 neurons, and 1 output neuron ("multi-layer perceptron").
        # The hidden neurons are named h1, h2, ... (h1.1, ..., h2.1, ... if there is more than one hidden layer), and
        # the outputs y (y1, y2, ... if there are several).
        rng = random.Random(seed)
        self.layers = []
        hidden = len(sizes) - 2
        for k, (n_in, n_out) in enumerate(zip(sizes, sizes[1:]), 1):
            if k == len(sizes) - 1:
                names = ["y"] if n_out == 1 else [f"y{j}" for j in range(1, n_out + 1)]
            else:
                names = [f"h{j}" if hidden == 1 else f"h{k}.{j}" for j in range(1, n_out + 1)]
            self.layers.append(Layer(n_in, rng, names))

    def __call__(self, xs):
        # The forward pass: the inputs through each layer in turn. Plain numbers become input Values once, here,
        # so every neuron of the first layer reads the same x1 and x2.
        xs = [x if isinstance(x, Value) else Value(float(x), label=f"x{i + 1}") for i, x in enumerate(xs)]
        for layer in self.layers:
            xs = layer(xs)
        return xs[0] if len(xs) == 1 else xs

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]


# XOR, with inputs and answers as -1 and 1: the answer is 1 when the two inputs differ, -1 when they are the same.
XOR = [((-1.0, -1.0), -1.0), ((-1.0, 1.0), 1.0), ((1.0, -1.0), 1.0), ((1.0, 1.0), -1.0)]


def neuron_out(w1, w2, b, x1, x2):
    # One neuron with plain numbers, for maps and tables: tanh(w1·x1 + w2·x2 + b).
    return Value(w1 * x1 + w2 * x2 + b).tanh().data


if __name__ == "__main__":
    # 1. One neuron, by hand. Weights 0.5 and -0.8, bias 0.2, on the input (1, -1).
    w1, w2, b, x1, x2 = 0.5, -0.8, 0.2, 1.0, -1.0
    total = w1 * x1 + w2 * x2 + b
    print("1. One neuron, by hand: weights 0.5 and -0.8, bias 0.2, input (1, -1)")
    print(f"   weighted sum + bias = 0.5 × 1 + (-0.8) × (-1) + 0.2 = {total:g}")
    print(f"   squashed:  tanh({total:g}) = {neuron_out(w1, w2, b, x1, x2):.4f}")
    print("\n   tanh squeezes any number into -1 .. 1: about the number itself near 0, flat far out")
    print("   " + "  ".join(f"{t:>5g}" for t in [-3, -2, -1, -0.5, 0, 0.5, 1, 2, 3]))
    print("   " + "  ".join(f"{Value(t).tanh().data:5.2f}" for t in [-3, -2, -1, -0.5, 0, 0.5, 1, 2, 3]))

    # 2. A neuron draws a line. tanh is 0 exactly where its input is 0, so the neuron's output is 0 along the
    #    straight line w1·x1 + w2·x2 + b = 0, positive on one side and negative on the other. Moving the weights
    #    turns the line; moving the bias slides it. That is all one neuron can do: split the input square in two
    #    with one straight line.
    print("\n2. The same neuron over the input square, x1 left to right, x2 bottom to top, both -1.5 .. 1.5")
    print("   @ above 0.5   + 0 to 0.5   - -0.5 to 0   = below -0.5     (the XOR corners are at ±1)")
    marks = {(True, True): "@", (True, False): "+", (False, False): "-", (False, True): "="}
    grid = [-1.5 + 3 * i / 24 for i in range(25)]
    for v in reversed(grid):
        row = ""
        for u in grid:
            out = neuron_out(w1, w2, b, u, v)
            row += marks[(out > 0, abs(out) > 0.5)]
        print("   " + row)
    print("\n   XOR wants the same sign at (1, 1) and (-1, -1), and the other sign at (1, -1) and (-1, 1):")
    print("   two opposite corners on one side of the line. Can one straight line do that?")
    print("   (Try it: uv run tools/neuron.py)")

    # 3. A layer and a network: 2 inputs, a layer of 4 neurons, 1 output neuron, the network lesson 1.6 will train.
    net = MLP([2, 4, 1])
    params = net.parameters()
    print(f"\n3. A network: 2 inputs -> 4 neurons -> 1 output.  Knobs: 4 × (2 + 1) + 1 × (4 + 1) = {len(params)}")
    print("   " + ", ".join(f"{p.label} {p.data:.2f}" for p in params))
    print("\n   The forward pass on the four XOR inputs. Untrained, so the outputs are arbitrary:")
    print(f"   {'x1':>4}  {'x2':>4}  {'output':>8}  {'XOR wants':>9}")
    for (a, c), want in XOR:
        print(f"   {a:4g}  {c:4g}  {net([a, c]).data:8.4f}  {want:9g}")
    assert len(params) == 17

    #    One forward pass is a graph like any other: walk() counts it, and backward() fills in every grad.
    y = net([1.0, -1.0])
    values, edges = walk(y)
    computed = [v for v in values if v.inputs]
    named = {v.label: v for v in values}
    x1, x2 = named["x1"], named["x2"]
    print(f"\n   One forward pass, input (1, -1): {len(values)} Values = {len(computed)} computed + {len(params)} "
          f"knobs + 2 inputs, {len(edges)} edges")
    assert (len(values), len(computed)) == (48, 29)
    y.backward()

    #    The check: backprop against nudging, for a few knobs and for x1. x1 feeds all four hidden neurons, so its
    #    grad is the sum of four shares, as f's was in lesson 1.3.
    print(f"   {'Value':>6}  {'backprop':>10}  {'nudging':>10}")
    for v in [params[0], params[2], params[12], params[16], x1]:
        def run(t, v=v):
            # The output with this one number set to t, everything else unchanged. The knobs are the same Values
            # in every forward pass; the inputs are read from x1 and x2 and made fresh.
            old, v.data = v.data, t
            out = net([x1.data, x2.data]).data
            v.data = old
            return out

        nudged = slope(run, v.data, 1e-6)
        print(f"   {v.label:>6}  {v.grad:10.5f}  {nudged:10.5f}")
        assert abs(v.grad - nudged) < 1e-4
    print("   (h1.w1 and h1.b have the same grad because x1 = 1: a nudge of h1.w1 moves h1's sum x1 times as much as"
          " a nudge of h1.b does.)")
