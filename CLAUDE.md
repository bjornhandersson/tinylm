# tinylm

A learning project for its owner, the lead (the user). What the lead understands is the deliverable. If he doesn't
understand the model, the work has failed, even if the model runs.

## Teaching

- Explain the concept first: what it is and why. Then write one small piece of code and explain every line of it,
  and every number, in the conversation. Then stop and wait for the lead to say he understands before writing the
  next piece. No code dumps. Go at his pace; he is new to ML.
- Build the toy by hand before using a library: no library comes in before its toy version has been built (autograd
  by hand before PyTorch's, BPE by hand before any tokenizer library). A library may read a file format (pyarrow for
  parquet); cleaning and modelling are built by hand.
- Stay on the rung: nothing from later rungs.
- Verify a rung by running what it says should run, and show the lead the output.

## Code

- Python with uv for training (rungs 0-8): NumPy for the from-scratch parts, then PyTorch or MLX on the Mac GPU from
  rung 3 on (the lead chooses). C on ESP-IDF for the on-device forward pass (rung 9).
- The smallest change; the code keeps few comments.
- No docs beyond this file, `README.md` and what an issue asks for.
- `data/` holds downloads and generated text; it is never committed.
