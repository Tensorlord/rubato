#!/bin/bash
# Run a command inside the NGC TensorFlow rootfs on the training VM (PRoot), with the address-space
# cap the issued store needs and every host directory the command reads bound into the rootfs.
#
# Usage: guest_proot.sh --settings FILE [--bind DIR]... [--status-file FILE] [--print] STAGE MODE WORKDIR -- COMMAND [ARGS...]
#   --settings FILE  KEY=VALUE lines naming this guest's installation (parsed, never sourced):
#                      ROOTFS               absolute path of the unpacked NGC root
#                      RESOURCE_DIR         absolute path of the directory holding tool/usr/bin/proot
#                      DRIVER_DIR           matched-driver projection (gpu mode only)
#                      DRIVER_PACKAGE_NAME  directory name under /usr/lib/wsl/drivers of the package (gpu mode only)
#                      DISPLAY_DRIVER_NAME  directory name under /usr/lib/wsl/drivers of the display driver (gpu mode only)
#   --bind DIR       an existing guest directory bound at the same path; repeat for the store transfer root
#                    and for the dataset directory (a path that is not bound is invisible inside the root)
#   --status-file FILE  where the command's exit status is recorded (default STAGE/run-status; must be under STAGE)
#   --print          print the command, one argument per line, and stop (no directory is created)
#   STAGE            guest directory owned by this operation (needs home/ and tmp/ children; bound read-write)
#   MODE             cpu = CUDA hidden, no driver projection; gpu = matched-driver projection bound
#   WORKDIR          working directory inside the rootfs (a path under STAGE)
#
# Exit status: the command's own. It runs inside the root through run_status.sh, which writes its status to the
# status file; PRoot 5.1.0 reports a signal death of the command as exit 0 (or 255), so PRoot's own status is never
# the result. A command killed by signal N exits 128+N (SIGSEGV is 139). A missing or unreadable status file exits
# 97 (never 0); a refusal of this launcher exits 2.
set -u

# Limits of the guest process. The address-space cap is 48 GiB: TensorFlow's GPU initialisation holds
# 29 to 37 GiB of address space before the 4.83 GB of mapped store arrays are added; 32 GiB failed.
ADDRESS_SPACE_BYTES=51539607552
FILE_SIZE_BYTES=2147483648
PROCESS_LIMIT=256

refuse() { echo "guest_proot refused: $1" >&2; exit 2; }
require_path() {  # require_path NAME VALUE: an absolute POSIX path in the closed grammar, no "..".
  [[ $2 =~ ^/[A-Za-z0-9._/-]+$ ]] && [[ $2 != *..* ]] || refuse "$1 is not an absolute path of [A-Za-z0-9._/-]"
}
require_name() {
  [[ $2 =~ ^[A-Za-z0-9._-]+$ ]] && [[ $2 != *..* ]] || refuse "$1 is not a directory name of [A-Za-z0-9._-]"
}

SETTINGS=""; PRINT=0; EXTRA_BINDS=(); STATUS_FILE=""
GUEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # holds run_status.sh, which the root must see
while [ $# -gt 0 ]; do
  case "$1" in
    --settings) [ $# -ge 2 ] || refuse "--settings needs a file"; SETTINGS="$2"; shift 2 ;;
    --bind) [ $# -ge 2 ] || refuse "--bind needs a directory"; EXTRA_BINDS+=("$2"); shift 2 ;;
    --status-file) [ $# -ge 2 ] || refuse "--status-file needs a file"; STATUS_FILE="$2"; shift 2 ;;
    --print) PRINT=1; shift ;;
    *) break ;;
  esac
done
[ -n "$SETTINGS" ] || refuse "--settings is required"
[ -f "$SETTINGS" ] || refuse "settings file not found"
[ $# -ge 3 ] || refuse "STAGE MODE WORKDIR are required"
STAGE="$1"; MODE="$2"; WORKDIR="$3"; shift 3
[ "${1:-}" = "--" ] && shift
[ $# -ge 1 ] || refuse "a command is required"

ROOTFS=""; RESOURCE_DIR=""; DRIVER_DIR=""; DRIVER_PACKAGE_NAME=""; DISPLAY_DRIVER_NAME=""
while IFS='=' read -r key value || [ -n "$key" ]; do
  case "$key" in
    ''|'#'*) ;;
    ROOTFS) ROOTFS="$value" ;;
    RESOURCE_DIR) RESOURCE_DIR="$value" ;;
    DRIVER_DIR) DRIVER_DIR="$value" ;;
    DRIVER_PACKAGE_NAME) DRIVER_PACKAGE_NAME="$value" ;;
    DISPLAY_DRIVER_NAME) DISPLAY_DRIVER_NAME="$value" ;;
    *) refuse "unknown settings key $key" ;;
  esac
done < "$SETTINGS"

case "$MODE" in cpu|gpu) ;; *) refuse "MODE is cpu or gpu" ;; esac
require_path ROOTFS "$ROOTFS"; require_path RESOURCE_DIR "$RESOURCE_DIR"
require_path STAGE "$STAGE"; require_path WORKDIR "$WORKDIR"; require_path GUEST_DIR "$GUEST_DIR"
[ -n "$STATUS_FILE" ] || STATUS_FILE="$STAGE/run-status"
require_path "--status-file" "$STATUS_FILE"
[[ $STATUS_FILE == "$STAGE"/* ]] || refuse "--status-file is not under STAGE"
if [ "$MODE" = gpu ]; then
  require_path DRIVER_DIR "$DRIVER_DIR"
  require_name DRIVER_PACKAGE_NAME "$DRIVER_PACKAGE_NAME"; require_name DISPLAY_DRIVER_NAME "$DISPLAY_DRIVER_NAME"
fi
for directory in "${EXTRA_BINDS[@]+"${EXTRA_BINDS[@]}"}"; do
  require_path "--bind" "$directory"
  [ -d "$directory" ] || refuse "--bind directory does not exist: $directory"
done

PROOT_DIR="$(dirname "$ROOTFS")"
BINDS=(-b /dev:/dev -b /proc:/proc -b /sys:/sys -b /usr/lib/wsl:/usr/lib/wsl
       -b "$PROOT_DIR:$PROOT_DIR" -b "$STAGE:$STAGE" -b "$GUEST_DIR:$GUEST_DIR")
for directory in "${EXTRA_BINDS[@]+"${EXTRA_BINDS[@]}"}"; do BINDS+=(-b "$directory:$directory"); done
if [ "$MODE" = gpu ]; then
  VIS=0
  PACKAGE="/usr/lib/wsl/drivers/$DRIVER_PACKAGE_NAME"
  LDP="/usr/lib/wsl/lib:$PACKAGE:/usr/local/cuda/lib64:/usr/local/cuda/extras/CUPTI/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64"
  BINDS+=(-b "$RESOURCE_DIR/nvcubins.bin:/usr/lib/wsl/drivers/$DISPLAY_DRIVER_NAME/nvcubins.bin!"
          -b "$DRIVER_DIR:$DRIVER_DIR"
          -b "$DRIVER_DIR/package:$PACKAGE!"
          -b "$DRIVER_DIR/lib/libcuda.so:/usr/lib/wsl/lib/libcuda.so!"
          -b "$DRIVER_DIR/lib/libcuda.so.1:/usr/lib/wsl/lib/libcuda.so.1!"
          -b "$DRIVER_DIR/lib/libcuda.so.1.1:/usr/lib/wsl/lib/libcuda.so.1.1!"
          -b "$DRIVER_DIR/lib/libdxcore.so:/usr/lib/wsl/lib/libdxcore.so!"
          -b "$DRIVER_DIR/lib/libd3d12.so:/usr/lib/wsl/lib/libd3d12.so!"
          -b "$DRIVER_DIR/lib/libd3d12core.so:/usr/lib/wsl/lib/libd3d12core.so!")
else
  VIS=-1
  LDP="/usr/local/cuda/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64"
fi

COMMAND=(/usr/bin/prlimit "--as=$ADDRESS_SPACE_BYTES" "--fsize=$FILE_SIZE_BYTES" "--nproc=$PROCESS_LIMIT" --core=0 --
  /usr/bin/env -i PATH=/usr/bin:/bin "LD_LIBRARY_PATH=$RESOURCE_DIR/tool/usr/lib/x86_64-linux-gnu"
  "HOME=$STAGE/home" "TMPDIR=$STAGE/tmp" "PROOT_TMP_DIR=$STAGE/tmp"
  "$RESOURCE_DIR/tool/usr/bin/proot" -r "$ROOTFS" "${BINDS[@]}" -w "$WORKDIR"
  /usr/bin/env -i "PATH=/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
  "LD_LIBRARY_PATH=$LDP" TF_ENABLE_ONEDNN_OPTS=0 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0
  "CUDA_VISIBLE_DEVICES=$VIS" CUDA_CACHE_DISABLE=1 CUDA_MODULE_LOADING=LAZY TF_USE_LEGACY_KERAS=1
  OMP_NUM_THREADS=1 TF_NUM_INTEROP_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_CPP_MIN_LOG_LEVEL=2
  LANG=C.UTF-8 LC_ALL=C.UTF-8 "HOME=$STAGE/home" "TMPDIR=$STAGE/tmp"
  /bin/bash "$GUEST_DIR/run_status.sh" "$STATUS_FILE" "$@")

if [ "$PRINT" = 1 ]; then
  printf '%s\n' "${COMMAND[@]}"
  exit 0
fi
mkdir -p "$STAGE/home" "$STAGE/tmp"
rm -f "$STATUS_FILE"  # a record left by an earlier run must not pass for this one

# The command runs as a child, never through exec: this script has to read the status record afterwards. A
# termination signal sent to this script is passed on to the child (stdin is kept: a background job would lose it).
"${COMMAND[@]}" <&0 &
CHILD=$!
trap 'kill -TERM "$CHILD" 2>/dev/null' TERM INT HUP
wait "$CHILD"; PROOT_STATUS=$?
while kill -0 "$CHILD" 2>/dev/null; do wait "$CHILD"; PROOT_STATUS=$?; done  # a trapped signal ends the first wait early
trap - TERM INT HUP

/bin/bash "$GUEST_DIR/run_status.sh" --read "$STATUS_FILE"
STATUS=$?
[ "$STATUS" -eq "$PROOT_STATUS" ] || echo "guest_proot: PRoot exited $PROOT_STATUS; the command's status is $STATUS (from $STATUS_FILE)" >&2
exit "$STATUS"
