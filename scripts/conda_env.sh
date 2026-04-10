# Source from other scripts: default training env is conda "sidharth".
# Override: CONDA_ENV=myenv bash scripts/run_grpo_8gpu.sh
#
# Conda and nvidia packages (e.g. cuda-nvcc) ship deactivate hooks that use unset variables
# (CUDAARCHS_BACKUP, etc.). Parent scripts often use `set -u`, which breaks those hooks.
# We disable nounset for this entire file, then restore the parent's setting at the end.

_nounset_was_on=0
case $- in *u*) _nounset_was_on=1 ;; esac
set +u

: "${CONDA_ENV:=sidharth}"

_conda_try_init() {
  if command -v conda >/dev/null 2>&1; then
    # shellcheck disable=SC2312
    eval "$(conda shell.bash hook)"
    return 0
  fi
  local d
  for d in "${CONDA_PREFIX:-}" "$HOME/miniconda3" "$HOME/mambaforge" "$HOME/anaconda3" "/opt/conda"; do
    if [[ -n "$d" && -f "$d/etc/profile.d/conda.sh" ]]; then
      # shellcheck disable=SC1090
      source "$d/etc/profile.d/conda.sh"
      return 0
    fi
  done
  return 1
}

if ! _conda_try_init; then
  echo "conda_env.sh: could not initialize conda (not on PATH and no known install)." >&2
  exit 1
fi

conda activate "${CONDA_ENV}"

if [[ "$_nounset_was_on" -eq 1 ]]; then
  set -u
fi
