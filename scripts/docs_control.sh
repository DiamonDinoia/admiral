#!/usr/bin/env bash
# Checks the manual against the sources, then plants defects in a copy. docs_api_check.py must
# name each one, and sphinx-build -W must stop at a missing literalinclude marker. SPHINX_BUILD
# replaces sphinx-build, to check that this script rejects a build that exits 0.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp -r docs README.md CMakeLists.txt "$tmp/"
ln -s "$PWD"/{.github,scripts,test,examples,include,src,python} "$tmp/"

python3 scripts/docs_api_check.py

plant() {  # plant <page> <text> <replacement>
    grep -qF -- "$2" "$tmp/$1" || { echo "FAIL: $1 does not contain: $2"; exit 1; }
    python3 - "$tmp/$1" "$2" "$3" <<'PY'
import pathlib, sys
page = pathlib.Path(sys.argv[1])
page.write_text(page.read_text().replace(sys.argv[2], sys.argv[3], 1))
PY
}
plant docs/cpp-api.md 'size_t size() const noexcept;' 'size_t size(int) const noexcept;'
plant docs/c-api.md 'size_t adm_plan_size(adm_plan plan);' 'int adm_plan_size(adm_plan plan);'
plant docs/fftw.md 'void fftw_cleanup(void);' ''
plant docs/fftw.md '[doc:ld-preload]' '[doc:no-such-marker]'
plant docs/build-options.md '`ADM_DISPATCH`' '`ADM_NO_SUCH_OPTION`'
plant README.md 'admiral::plan<double> p(n);' 'admiral::plan<double> p(n, 0);'
plant docs/install.md 'pip install .' 'pip install --user .'

rc=0
out=$(python3 scripts/docs_api_check.py "$tmp" 2>&1) || rc=$?
if [[ $rc -eq 0 ]]; then echo "FAIL: docs_api_check.py exited 0 with planted defects"; exit 1; fi
for defect in 'not in the header: size_t size(int)const noexcept' \
              'not in the header: int adm_plan_size(adm_plan plan)' \
              'function without a description: fftw_cleanup' \
              'option without a description: ADM_DISPATCH' \
              'code block that is in no example: const std::size_t n = 1024;' \
              'command that CI does not run: pip install --user .'; do
    grep -F "$defect" <<<"$out" || { echo "FAIL: not reported: $defect"; exit 1; }
done

rc=0
out=$(${SPHINX_BUILD:-sphinx-build} -W --keep-going -b html "$tmp/docs" "$tmp/out" 2>&1) || rc=$?
if [[ $rc -eq 0 ]]; then echo "FAIL: sphinx-build exited 0 with a missing marker"; exit 1; fi
grep -F 'start-after pattern not found: [doc:no-such-marker]' <<<"$out"
echo "PASS: every planted defect was reported"
