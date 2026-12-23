#!/bin/sh
# Compiler launcher of the noise build: -ffp-contract=off goes last, after the -ffast-math of
# the admiral targets, which sets contraction to fast again under clang.
exec "$@" -ffp-contract=off
