# BayesForge

Install with `pip install .` and run `bayesforge --help`. Tested locally on Windows with Python 3.12.9. The CLI exposes functions in `bayesforge.api`. Use `bayesforge COMMAND --help` for arguments. Commands include sample infer fit diagnose predict visualize benchmark compare.

Run `python experiment.py > results.json` from a writable experiment directory containing the script after installation. This regenerates artifacts and may overwrite previous runs. See results.json for local measurements. CUDA memory counts PyTorch allocations only. Timings depend on hardware and include setup unless indicated.

## Posterior inference

Run `bayesforge sample --method hmc`, then `bayesforge diagnose` and `bayesforge visualize`. fit trains sine regression and predict accepts a list. The distribution is named waybe-bayesforge. Avoid environments containing another bayesforge module.

distribution(name,*args) validates PyTorch distribution parameters. posterior combines scalar-event log densities. infer(model,a,b,total,observed) takes Beta shapes and counts, Gamma shape/rate and exposure/count or Normal mean/variance and unit-noise sample size/sum. Normal evidence refers to the sum. linear assumes standard normal weights and known noise. predictive returns the observation distribution.

chains(fn,x,method) takes one log density per row with unconstrained starting points [chains, dimensions]. MH proposal(x,step) returns candidates and reverse-minus-forward log proposal. HMC uses unit mass and fixed leapfrog count. Step adaptation ends at warmup. gibbs uses Gaussian full conditionals. diagnose expects [chains,draws,dimensions] with nonconstant chains. Classical split R-hat and within-chain positive-pair ESS are approximate and can miss poor mixing. Inspect traces and errors. Beta sampling uses logit coordinates with Jacobian. VI uses reparameterized diagonal Gaussians and cannot capture correlation.

BayesianMLP.objective supports regression at known noise SD 0.15 and classification via integer labels. fit checks held-out predictive means and moment-matched Gaussian intervals. GPU benchmark covers logsumexp only. No convergence guarantee.
