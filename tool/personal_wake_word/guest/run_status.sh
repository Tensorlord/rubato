#!/bin/bash
# Record the true exit status of a command, and read it back.
#
# Run (inside the PRoot root, as the command guest_proot.sh launches):
#   run_status.sh STATUS_FILE COMMAND [ARGS...]
#     Runs the command as a child (never exec), writes its status to STATUS_FILE (one decimal integer and a
#     newline, renamed into place) and exits with that status. A death by signal N is 128+N, as bash reports it
#     (SIGSEGV is 139). PRoot 5.1.0 reports such a death as exit 0 or 255 to its caller, so the caller must not
#     trust PRoot's own status.
#
# Read (outside the root, by guest_proot.sh):
#   run_status.sh --read STATUS_FILE
#     Exits with the recorded status. A missing or unreadable status file exits with MISSING_STATUS_EXIT,
#     never 0.
set -u

# Exit code of "no usable status record": the command's own statuses are 0 to 255 and a launcher refusal is 2.
MISSING_STATUS_EXIT=97

if [ "${1:-}" = "--read" ]; then
  [ $# -eq 2 ] || { echo "run_status: --read needs STATUS_FILE" >&2; exit "$MISSING_STATUS_EXIT"; }
  status_file="$2"
  [ -f "$status_file" ] || { echo "run_status: no status record at $status_file" >&2; exit "$MISSING_STATUS_EXIT"; }
  value=""
  read -r value < "$status_file" || [ -n "$value" ]
  if [[ $value =~ ^[0-9]{1,3}$ ]] && [ "$((10#$value))" -le 255 ]; then
    exit "$((10#$value))"
  fi
  echo "run_status: status record at $status_file is not an exit status" >&2
  exit "$MISSING_STATUS_EXIT"
fi

[ $# -ge 2 ] || { echo "run_status: STATUS_FILE and a command are required" >&2; exit 2; }
status_file="$1"; shift
"$@"
status=$?
partial="$status_file.partial.$$"
if printf '%s\n' "$status" > "$partial" && mv -f "$partial" "$status_file"; then
  :
else
  echo "run_status: could not write $status_file" >&2
  rm -f "$partial"
fi
exit "$status"
