# Running denoising steps in parallel for a robot action model (ECE/CS 759 project)

Flow-matching vision-language-action models (pi0, SmolVLA) generate an action chunk by running `d` denoising steps one after another.
This project tests whether several steps can be evaluated in one batched network call and fixed with a parallel prefix sum
(Picard iteration), using our own CUDA kernels, and measures call cost vs window size W, rounds R to converge, and end-to-end speedup.

- Proposal: `hpc_project_proposal.pdf`
- Plan: `PLAN.md` (5 phases)
- Experimental work lives on the `kv-expt` branch (baseline implementation, profiling results).

**Status:** planning stage; no code on this branch.

Team: Khyathi Vagolu, Amogh Dixit, Lekha Ravichandran, Maithil Mehta, Shivam Mittal.
