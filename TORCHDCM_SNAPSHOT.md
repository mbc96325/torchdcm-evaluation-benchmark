# TorchDCM source snapshot

The `torchdcm/` directory is an unmodified source snapshot of the public
[TorchDCM repository](https://github.com/mbc96325/torchdcm) at:

- release tag: `v0.1.2`
- Git commit: `86bd009795b86f4589403c34c988161d02eb94cc`
- package version: `0.1.2`

The snapshot was extracted with `git archive v0.1.2 torchdcm`. It is committed
here so that the core benchmark experiments use the exact implementation
evaluated in the manuscript without downloading TorchDCM from PyPI or cloning
a second repository.

The standalone benchmark package installs this local directory through the
root `pyproject.toml`. The actively maintained package and its later releases
remain in the separate TorchDCM repository. The copyright holder distributes
this archived source under the repository's [MIT License](LICENSE).

## TRC experiments

Tables 8 and 12–14 and the report in Appendix A use the same release with
[these four source changes](trc/torchdcm.patch). They affect dataset transfers,
MNL and NL design compilation, and mixed logit utility evaluation.
The [runner](trc/run.sh) copies the release into a new workspace, applies the
patch there and verifies the [four SHA-256 checksums](trc/patched.sha256)
before importing the package. Both source trees report version 0.1.2.
Use the benchmark commit and the table number to identify the implementation.
