#!/bin/bash
# Use Apple Command Line Tools git (avoids broken /usr/bin/git + Xcode.app mismatch).
export DEVELOPER_DIR=/Library/Developer/CommandLineTools
export PATH="/Library/Developer/CommandLineTools/usr/bin:$PATH"
exec git "$@"
