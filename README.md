# Running denoising steps in parallel for a robot action model (ECE/CS 759 project)

Flow-matching vision-language-action models (pi0, SmolVLA) generate an action chunk by running `d` denoising steps one after another.
This project tests whether several steps can be evaluated in one batched network call and fixed with a parallel prefix sum
(Picard iteration), using our own CUDA kernels, and measures call cost vs window size W, rounds R to converge, and end-to-end speedup.

- Proposal: `hpc_project_proposal.pdf`
- Plan: `PLAN.md` (5 phases)
- Phase 1 results: `docs/phase1/summary.md` (start here), `docs/phase1/deep-dive.md` (details)
- Working with Claude Code: `CLAUDE.md` (layout, how to run on Euler, rules for honest numbers)

**Status:** Phase 1 done: the action expert runs on the GPU (bf16, CUDA Graphs, custom
attention), 5.29 ms per action chunk, validated against PyTorch. Next: Phase 2 (measure the
number of Picard rounds R in PyTorch).

Team: Amogh Dixit, Khyathi Vagolu, Lekha Ravichandran, Maithil Mehta, Shivam Mittal.
