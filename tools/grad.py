# Type an expression, and get every input's slope two ways: by backpropagation and by nudging (lesson 1.3).
#   uv run tools/grad.py "(a*b + c)*k" a=2 b=-3 c=10 k=-2     one expression, then exit
#   uv run tools/grad.py                                       interactive: an expression, then its values; Ctrl-D quits
#   --draw also saves a picture of the graph, with every Value's grad, to data/grad.png.
# +, -, * and tanh(...) so far, and plain numbers (3*a). A later lesson adds more operations.
import argparse
from pathlib import Path

from lessons.ch1.backprop import compare
from tinylm.value import Value, order, show, wrap

DATA = Path(__file__).parent.parent / "data"


def builder(expression):
    # Returns build(**numbers): the expression, built from the numbers into fresh Values every time it is
    # called. Fresh, because backward() adds into grad: reusing the same Values would add the slopes up again.
    #
    # The expression is read by Python itself (eval), with the inputs as Values, so a * b calls Value.__mul__
    # and records the graph. eval runs whatever it is given, which would be dangerous on text from someone
    # else, like a web form. Here it is your own text on your own Mac, the same as typing it into `uv run
    # python`, and with no builtins handed in it can't even reach open() or import by accident.
    code = compile(expression, "<expression>", "eval")

    def build(**numbers):
        inputs = {name: Value(x, label=name) for name, x in numbers.items()}
        inputs["tanh"] = lambda v: wrap(v).tanh()  # lesson 1.5: tanh(a*b + c) works too
        out = wrap(eval(code, {"__builtins__": {}}, inputs))  # wrap: an expression can be just a number
        # The steps in between have no names of their own; number them t1, t2, ... in the order they were
        # computed, so the tree and the picture can show them.
        steps = [v for v in order(out) if v.inputs and v is not out]
        for i, v in enumerate(steps, 1):
            v.label = f"t{i}"
        if out.inputs:
            out.label = "out"
        return out

    return build


def run(expression, assignments, draw):
    # One expression: parse its values, compare backprop with nudging, and print the graph with its grads.
    try:
        numbers = {}
        for item in assignments:
            name, _, x = item.partition("=")
            numbers[name.strip()] = float(x)
        build = builder(expression)
        print(f"\n{expression}  =  {build(**numbers).data:g}\n")
        root, worst = compare(build, numbers)
    except ValueError:
        print("values look like a=2 b=-3: a name, =, a number")
        return
    except SyntaxError:
        print("that expression doesn't parse; try something like (a*b + c)*k")
        return
    except NameError as e:
        print(f"{e}: give it a value, like {e.name}=1")
        return
    except (TypeError, ZeroDivisionError):
        print("only +, -, * and tanh() so far, and plain numbers: tanh(a*b - 3*c) works; a/b and a**2 come later")
        return
    # The difference column: nudging is a little off (lesson 1.1 part 1), more where the slope itself changes
    # fast, as in a*a*a. Backprop is exact; the difference is nudging's error.
    print(f"\n   largest difference: {worst:.1e}  (nudging's own error, lesson 1.1; it grows where the slope"
          " changes fast, as in a*a*a)\n")
    show(root, grads=True)
    if draw:
        import matplotlib

        matplotlib.use("Agg")  # draw straight to a file, no window
        import matplotlib.pyplot as plt

        from plots.plot_graph import draw as draw_graph

        DATA.mkdir(exist_ok=True)
        fig, ax = plt.subplots(figsize=(10, 5))
        draw_graph(ax, root, expression, grads=True)
        fig.tight_layout()
        fig.savefig(DATA / "grad.png", dpi=120)
        print(f"\n   wrote {DATA / 'grad.png'}")


def main():
    parser = argparse.ArgumentParser(description="Every input's slope, by backprop and by nudging.")
    parser.add_argument("expression", nargs="?", help='for example "(a*b + c)*k"')
    parser.add_argument("values", nargs="*", help="for example a=2 b=-3 c=10 k=-2")
    parser.add_argument("--draw", action="store_true", help="also save the graph with its grads to data/grad.png")
    args = parser.parse_args()
    if args.expression:
        run(args.expression, args.values, args.draw)
        return
    print("Type an expression of +, -, * and tanh(), then its values. Ctrl-D quits.")
    while True:
        try:
            expression = input("\nexpression> ").strip()
            if not expression:
                continue
            values = input("values (like a=2 b=-3)> ").split()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        run(expression, values, args.draw)


if __name__ == "__main__":
    main()
