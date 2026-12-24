# tinylm

A learning project for its owner, the lead (the user). What the lead understands is the deliverable. If he doesn't
understand the model, the work has failed, even if the model runs.

## Teaching

- Every lesson is a PR: one concept, one small PR to main that closes its lesson issue, branched from fresh main.
  Each chapter is an issue; its sub-issues are the lessons. Tooling and setup go in a plain PR, not a lesson.
  The PR description is the lesson: the concept and why, a walk through the diff in reading order, every number
  explained, what to run with its real output, and one or two things to try. Plain words; he is new to ML. The
  lead's merge means he understood it; the next lesson's PR opens only after that. His questions, and choices for
  him, go through the Captain, the session that coordinates the crew.
- Lessons teach language-model concepts, never tooling or plumbing.
- Code comments teach: explain the why next to the code, generously, in plain words.
- Build the toy by hand before using a library: no library comes in before its toy version has been built (autograd
  by hand before PyTorch's, BPE by hand before any tokenizer library). A library may read a file format (pyarrow for
  parquet); cleaning and modelling are built by hand.
- Stay on the lesson: nothing from later lessons or chapters.
- Verify a lesson by running what it says should run; its real output goes in the PR description.

## Code

- Python with uv for training (chapters 0-8): NumPy for the from-scratch parts, then PyTorch or MLX on the Mac GPU
  from chapter 3 on (the lead chooses). C on ESP-IDF for the on-device forward pass (optional chapter 9).
- The smallest change.
- No docs beyond this file, `README.md` and what an issue asks for.
- `data/` holds downloads and generated text; it is never committed.
