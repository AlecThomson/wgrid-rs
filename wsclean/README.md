# WSClean

`vendor` is a [copy of WSClean](https://github.com/AlecThomson/wsclean/tree/wgridrs) that can use wgridrs. The tests
compare it with the other gridders of WSClean and with direct sums. They run on every pull request.

To run them, install the C library with support for your GPU, and create the environment in `environment.yml`.
Then build EveryBeam, IDG and WSClean, get the data, and start the tests:

```bash
git submodule update --init wsclean/vendor
bash wsclean/dependencies.sh $PWD/dependencies
bash wsclean/build.sh "$PWD/dependencies;$PWD/installed"
curl -L https://support.astron.nl/software/ci_data/wsclean/LOFAR_3C196.ms.tar.bz2 | tar -xj
PATH=$PWD/wsclean/build:$PATH MEASUREMENT_SET=$PWD/LOFAR_3C196.ms pytest wsclean/test_wsclean.py
```

Dependabot proposes to move `vendor` when the branch `wgridrs` has changed. To do so by hand, use
`git submodule update --remote wsclean/vendor`. Do not rewrite that branch, because older versions of this repository
refer to its commits.
